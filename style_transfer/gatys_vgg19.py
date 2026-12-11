"""冻结 VGG19，利用内容特征与 Gram 矩阵优化输入像素。"""
import os
import time
from pathlib import Path
import torch
from torch import nn
from torchvision.models import vgg19, VGG19_Weights
from torchvision import transforms
from PIL import Image, ImageOps


def load_image(path, size, device):
    image = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    width, height = image.size
    image = image.resize((round(width*size/max(width,height)), round(height*size/max(width,height))), Image.Resampling.LANCZOS)
    return transforms.ToTensor()(image).unsqueeze(0).to(device)


def gram(x):
    b, c, h, w = x.shape
    features = x.reshape(b,c,h*w)
    return features @ features.transpose(1,2) / (c*h*w)


class VGGFeatures(nn.Module):
    def __init__(self, cache_dir):
        super().__init__()
        torch.hub.set_dir(str(cache_dir))
        # 构造器下载官方有校验的预训练权重；不使用随机权重替代。
        self.net = vgg19(weights=VGG19_Weights.DEFAULT).features.eval()
        names, block, conv = {}, 1, 0
        for i, layer in enumerate(self.net):
            if isinstance(layer, nn.Conv2d):
                conv += 1; names[i] = f'conv{block}_{conv}'
            elif isinstance(layer, nn.ReLU):
                self.net[i] = nn.ReLU(inplace=False)
            elif isinstance(layer, nn.MaxPool2d):
                self.net[i] = nn.AvgPool2d(2,2); block += 1; conv = 0
        self.names = names
        self.register_buffer('mean', torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std', torch.tensor([.229,.224,.225])[None,:,None,None])
        self.requires_grad_(False)

    def forward(self, x, layers):
        x = (x-self.mean)/self.std
        result = {}
        for i, layer in enumerate(self.net):
            x = layer(x)
            if self.names.get(i) in layers:
                result[self.names[i]] = x
            if len(result) == len(set(layers)):
                break
        if set(result) != set(layers):
            raise ValueError(f'未知特征层: {set(layers)-set(result)}')
        return result


def total_variation(image):
    """按相邻像素对取均值的各向异性TV，避免像素数直接放大损失。"""
    return (image[:,:,:,1:]-image[:,:,:,:-1]).abs().mean() + (image[:,:,1:,:]-image[:,:,:-1,:]).abs().mean()


def transfer(extractor, content, style, cfg, beta, style_layers, initial=None, max_wall_seconds=None):
    wall_start = time.perf_counter()
    content_layer = cfg['content_layer']
    layers = list(set(style_layers + [content_layer]))
    with torch.no_grad():
        content_target = extractor(content, [content_layer])[content_layer]
        style_target = {k: gram(v) for k,v in extractor(style, style_layers).items()}
    if initial is not None and initial.shape != content.shape:
        raise ValueError('多尺度初始化必须与当前内容张量同形状')
    image = (content if initial is None else initial).detach().clone().requires_grad_(True)
    tv_weight = float(cfg.get('tv_weight', 0))
    # 每个外层 step 恰为一次 L-BFGS 更新；线搜索可额外调用 closure。
    optimizer = torch.optim.LBFGS([image], lr=1, max_iter=1, history_size=20, line_search_fn='strong_wolfe')
    calls, history = 0, []
    start = time.perf_counter()
    def losses():
        features = extractor(image, layers)
        content_loss = nn.functional.mse_loss(features[content_layer], content_target)
        style_loss = sum(nn.functional.mse_loss(gram(features[k]), style_target[k]) for k in style_layers) / len(style_layers)
        return content_loss, style_loss
    def closure():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        c, s = losses()
        loss = cfg['content_weight']*c + beta*s
        if tv_weight:
            loss = loss + tv_weight*total_variation(image)
        loss.backward(); calls += 1
        return loss
    # 相对TV按初始主损失/TV归一化，只匹配初始目标值比例，不匹配梯度强度。
    initial_primary = initial_tv = None
    if cfg.get('relative_tv_fraction') is not None:
        with torch.no_grad():
            c0,s0=losses();initial_primary=(cfg['content_weight']*c0+beta*s0).item()
            initial_tv=total_variation(image).item()
        tv_weight=float(cfg['relative_tv_fraction'])*initial_primary/(initial_tv+1e-8)
    completed = 0
    for step in range(1,cfg['steps']+1):
        if max_wall_seconds is not None and completed:
            if image.device.type=='cuda': torch.cuda.synchronize()
            if time.perf_counter()-wall_start >= max_wall_seconds: break
        optimizer.step(closure)
        with torch.no_grad():
            image.clamp_(0,1)
        completed = step
        if step == 1 or step % 25 == 0 or step == cfg['steps']:
            with torch.no_grad():
                c,s = losses()
            row = dict(step=step, content_loss=c.item(), style_loss=s.item(),
                       weighted_total=(cfg['content_weight']*c+beta*s).item())
            if tv_weight:
                with torch.no_grad(): tv = total_variation(image).item()
                row.update(tv_loss=tv, weighted_total=row['weighted_total']+tv_weight*tv)
            history.append(row)
            print('style', beta, style_layers, row, flush=True)
    if history[-1]['step'] != completed:
        with torch.no_grad(): c,s=losses();tv=total_variation(image).item()
        history.append(dict(step=completed,content_loss=c.item(),style_loss=s.item(),
            weighted_total=(cfg['content_weight']*c+beta*s).item()+tv_weight*tv,tv_loss=tv))
    if image.device.type=='cuda':
        torch.cuda.synchronize()
    return image.detach(), dict(beta=beta, style_layers=style_layers, history=history,
        seconds=time.perf_counter()-start, closure_calls=calls, steps=completed,requested_steps=cfg['steps'],
        end_to_end_seconds=time.perf_counter()-wall_start,wall_budget=max_wall_seconds,
        effective_tv_weight=tv_weight,relative_tv_fraction=cfg.get('relative_tv_fraction'),initial_primary=initial_primary,initial_tv=initial_tv,
        content_weight=cfg['content_weight'], gram_normalization='C*H*W; mean over style layers',
        content_shape=list(content.shape), style_shape=list(style.shape))
