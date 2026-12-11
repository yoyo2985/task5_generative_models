"""AdaIN发布版编码器/解码器推理包装，保留上游MIT授权与匹配结构。"""
import importlib.util
import sys
import torch
from torch.nn import functional as F
from common import ROOT,device_auto


def load_adain():
    directory=ROOT/'third_party/adain'
    fspec=importlib.util.spec_from_file_location('_task5_adain_function',directory/'function.py')
    functions=importlib.util.module_from_spec(fspec);fspec.loader.exec_module(functions)
    previous=sys.modules.get('function');sys.modules['function']=functions
    try:
        spec=importlib.util.spec_from_file_location('_task5_adain_net',directory/'net.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:
        if previous is None:sys.modules.pop('function',None)
        else:sys.modules['function']=previous
    encoder=module.vgg;decoder=module.decoder
    encoder.load_state_dict(torch.load(ROOT/'data/adain/vgg_normalised.pth',map_location='cpu',weights_only=True))
    decoder.load_state_dict(torch.load(ROOT/'data/adain/decoder.pth',map_location='cpu',weights_only=True))
    encoder=torch.nn.Sequential(*list(encoder.children())[:31]).to(device_auto()).eval().requires_grad_(False)
    decoder.to(device_auto()).eval().requires_grad_(False)
    return encoder,decoder,functions.adaptive_instance_normalization


@torch.no_grad()
def stylize(models,content,style,strength=1.0):
    encoder,decoder,adain=models
    h,w=content.shape[-2:];pad_h=(-h)%8;pad_w=(-w)%8
    padded=F.pad(content,(0,pad_w,0,pad_h),mode='reflect') if pad_h or pad_w else content
    c=encoder(padded);s=encoder(style);target=adain(c,s)
    output=decoder(strength*target+(1-strength)*c)
    return output[:,:,:h,:w].clamp(0,1)
