import torch
from torch import nn

from train.qat_w4 import W4Linear, apply_w4, export_w4_layer, w4_codes, w4_targets


def test_codes_are_odd_and_bounded_and_rtn_matches_engine_rule():
    torch.manual_seed(0)
    w = torch.randn(32, 64)
    step = w.abs().amax(dim=1, keepdim=True) / 15
    q = w4_codes(w, step)
    assert torch.all(q.remainder(2) == 1) and q.min() >= -15 and q.max() <= 15
    # engine PackedW4::quantize_rtn: u = round_half_even((w * 15 / max + 15) / 2)
    u = torch.clamp(torch.round((w * (15 / w.abs().amax(dim=1, keepdim=True)) + 15) * 0.5), 0, 15)
    assert torch.equal(q, 2 * u - 15)


def test_w4linear_gradients_reach_weight_and_step():
    lin = nn.Linear(16, 8)
    lin.__class__ = W4Linear
    lin.init_step()
    y = lin(torch.randn(5, 16)).pow(2).sum()
    y.backward()
    assert lin.weight.grad is not None and lin.weight.grad.abs().sum() > 0
    assert lin.w4_step.grad is not None and lin.w4_step.grad.abs().sum() > 0


def test_targets_skip_stem_joiner_and_kept_tails():
    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Module()
            self.stem.out = nn.Linear(2432, 384)
            self.ff = nn.Module()
            self.ff.w1 = nn.Linear(384, 1536)
            self.ff.w2 = nn.Linear(1536, 384)
            self.odd = nn.Linear(12, 4)

    m = nn.Module()
    m.encoder = Enc()
    m.joiner = nn.Linear(384, 320)
    assert w4_targets(m) == ["encoder.ff.w1", "encoder.ff.w2"]
    assert w4_targets(m, ("ff.w2",)) == ["encoder.ff.w1"]
    names = apply_w4(m, ("ff.w2",))
    t = export_w4_layer(dict(m.named_modules())[names[0]])
    assert t["codes"].dtype == torch.int8 and t["codes"].shape == (1536, 384)
    assert torch.equal(t["wsum"], t["codes"].float().sum(1) * t["scale"])
