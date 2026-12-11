"""SN注册保留训练随机流、原始权重；检查前后向和恢复。"""
import torch
from common import seed_all,device_auto,write_json
from models import build_model
from train_gan import spectral_normalize_discriminator
from mechanisms_common import OUT


def main():
    seed_all(42);g,d=[m.to(device_auto()) for m in build_model('dcgan')]
    cpu=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state().clone() if device_auto().type=='cuda' else None
    before={key:value.clone() for key,value in d.state_dict().items()}
    spectral_normalize_discriminator(d)
    assert torch.equal(cpu,torch.get_rng_state())
    if cuda is not None:assert torch.equal(cuda,torch.cuda.get_rng_state())
    for key,value in before.items():
        target=key.replace('.weight','.weight_orig') if key.rsplit('.',1)[0] in ['net.0','net.2','net.5'] and key.endswith('.weight') else key
        assert torch.equal(value,d.state_dict()[target]),key
    fake=g(torch.randn(8,100,device=device_auto()))
    loss=torch.nn.functional.binary_cross_entropy_with_logits(d(fake),torch.ones(8,device=device_auto()))
    loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters())
    state=d.state_dict();_,restored=build_model('dcgan');restored.to(device_auto());spectral_normalize_discriminator(restored);restored.load_state_dict(state)
    d.eval();restored.eval()
    with torch.no_grad():assert torch.equal(d(fake),restored(fake))
    write_json(OUT/'sn_logic_check.json',dict(state='passed',random_stream_preserved=True,original_weights_preserved=True,
        finite_gradients=True,restored_forward_bitwise_equal=True))


if __name__=='__main__':main()
