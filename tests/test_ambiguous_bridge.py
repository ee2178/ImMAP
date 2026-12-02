"""sb/ambiguous_bridge.py: the delta-bridge samplers against the bridge sampler they extend.

    python -m tests.test_ambiguous_bridge
"""

import os
import sys
import types

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "tests")]
sys.modules.setdefault("lpips", types.ModuleType("lpips"))

from models.tgvn import BridgeTGVN                                          # noqa: E402
from sb.ambiguous_bridge import ambiguity, ambiguous_sample, dc, dc_inv     # noqa: E402
from sb.base import build_schedule                                          # noqa: E402
from sb.i2sb_recon import i2sb_recon_sample                                 # noqa: E402
from test_i2sb_recon import N, OFF_KW, paired_phantom                       # noqa: E402
from training.i2sb_recon import _offline_pair                               # noqa: E402

TAU, NFE = 0.19, 4


def _setup():
    torch.manual_seed(0)
    b, _ = paired_phantom(1, seed=0)
    net = BridgeTGVN(guided=True, cond_sigma=True, num_cascades=2, sens_chans=4, sens_pools=2,
                     chans=8, pools=2, kind="brownian", tau=TAU, n_points=N).eval()
    with torch.no_grad():                         # a live output path, as a trained net has
        for p in net.parameters():
            p.add_(0.01 * torch.randn_like(p))
    x0, x1, y, E, sn, _, _, guide = _offline_pair(b, "cpu", x1_source="guide", net=net,
                                                  fill_maps=True, **dict(OFF_KW, noise_std=0.0))
    sched = build_schedule(kind="brownian", tau=TAU, n_points=N)
    return net, x0, x1, y, E, sn, guide, sched


def _run(fn, seed=1):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return fn()


def test_standard_and_x0_dc_reproduce_the_bridge_sampler():
    net, x0, x1, y, E, sn, guide, sched = _setup()
    kw = dict(sigma_n=sn, guide=guide, nfe=NFE)
    for dci, mode in ((0, "standard"), (7, "x0_dc")):
        ref = _run(lambda: i2sb_recon_sample(net, y, E, sched, x1=x1, verbose=False,
                                             dc_iters=dci, dc_lam=2.0, **kw)[0])
        out = _run(lambda: ambiguous_sample(net, y, E, sched, x1, mode=mode, lam_x0=2.0,
                                            x0_iters=7, **kw)[0])
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4), \
            (mode, float((out - ref).abs().max()))


def _support(x):
    """A hard support: a central box (0 outside), the shape the dump's sampler takes."""
    s = torch.zeros_like(x.real)
    H, W = s.shape[-2:]
    s[..., H // 6: H - H // 6, W // 5: W - W // 5] = 1
    return s


def test_with_a_hard_support_standard_and_x0_dc_are_the_dump_sampler():
    """A SUPPORT_MASK run: the dump masks every prediction (and, with support_state, the state);
    ambiguous_sample must do the same to reproduce it."""
    net, x0, x1, y, E, sn, guide, sched = _setup()
    sup = _support(x1)
    kw = dict(sigma_n=sn, guide=guide, nfe=NFE, support=sup)
    for state in (False, True):
        for dci, mode in ((0, "standard"), (7, "x0_dc")):
            ref = _run(lambda: i2sb_recon_sample(net, y, E, sched, x1=x1, verbose=False,
                                                 dc_iters=dci, dc_lam=2.0, support_state=state,
                                                 **kw)[0])
            out = _run(lambda: ambiguous_sample(net, y, E, sched, x1, mode=mode, lam_x0=2.0,
                                                x0_iters=7, support_state=state, **kw)[0])
            assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4), \
                (mode, state, float((out - ref).abs().max()))
        # the support matters here: without it, it is another sampler
        bare = _run(lambda: ambiguous_sample(net, y, E, sched, x1, mode="standard", sigma_n=sn,
                                             guide=guide, nfe=NFE)[0]) * sup
        assert not torch.allclose(bare, ref, atol=1e-4)


def test_exact_with_a_hard_support_is_dc_of_the_standard_state():
    net, x0, x1, y, E, sn, guide, sched = _setup()
    sup = _support(x1)
    kw = dict(sigma_n=sn, guide=guide, nfe=NFE, support=sup)
    for state in (False, True):
        _, _, u0 = _run(lambda: ambiguous_sample(net, y, E, sched, x1, mode="standard",
                                                 support_state=state, **kw))
        ex = _run(lambda: ambiguous_sample(net, y, E, sched, x1, mode="exact", delta2=0.5,
                                           dc_iters=60, support_state=state, **kw)[0])
        want = dc(u0, y, E, 0.5, 60) * sup
        assert float((ex - want).abs().max() / want.abs().max()) < 1e-3, state


def test_dc_inv_inverts_dc_and_fixes_consistent_images():
    _, x0, x1, y, E, *_ = _setup()
    yc = E.forward(x0)                                     # exactly consistent data
    for d2 in (2.0, 0.1):
        v = x1 + 0.1 * torch.randn_like(x1)
        back = dc_inv(dc(v, yc, E, d2, 60), yc, E, d2)
        assert float((back - v).abs().max() / v.abs().max()) < 1e-3, d2
        fix = dc(x0, yc, E, d2, 60)
        assert float((fix - x0).abs().max() / x0.abs().max()) < 1e-4, d2
    s2, a_min = ambiguity(E, x0.shape, 2.0)
    assert 0.5 < s2 <= 1.0 + 1e-3 and abs(a_min - 2.0 / (2.0 + s2)) < 1e-9


def test_exact_delta_bridge_feeds_the_net_the_standard_trajectory():
    """The exact delta-bridge maps back before every query, so the net sees the standard
    sampler's states and the result is DC of the standard result -- to CG accuracy."""
    net, x0, x1, y, E, sn, guide, sched = _setup()
    kw = dict(sigma_n=sn, guide=guide, nfe=NFE)
    t_std, t_ex = [], []
    std = _run(lambda: ambiguous_sample(net, y, E, sched, x1, mode="standard", trace=t_std,
                                        **kw)[0])
    for d2 in (2.0, 0.5):
        t_ex.clear()
        ex = _run(lambda: ambiguous_sample(net, y, E, sched, x1, mode="exact", delta2=d2,
                                           dc_iters=60, trace=t_ex, **kw)[0])
        for a, b in zip(t_std, t_ex):
            rel = float((a["state"] - b["state"]).abs().max() / a["state"].abs().max())
            assert rel < 1e-3, (d2, a["step"], rel)
        want = dc(std, y, E, d2, 60)
        assert float((ex - want).abs().max() / want.abs().max()) < 1e-3, d2


def test_state_dc_differs_and_pins_the_measured_data():
    """state_dc is a different sampler (the net sees DC'd states), and at small delta its result
    agrees with the data on what E measures far better than the standard sampler's."""
    net, x0, x1, y, E, sn, guide, sched = _setup()
    kw = dict(sigma_n=sn, guide=guide, nfe=NFE)
    std = _run(lambda: ambiguous_sample(net, y, E, sched, x1, mode="standard", **kw)[0])
    sdc = _run(lambda: ambiguous_sample(net, y, E, sched, x1, mode="state_dc", delta2=0.01,
                                        dc_iters=60, **kw)[0])
    assert not torch.allclose(std, sdc, atol=1e-4)
    res = lambda x: float((E.forward(x) - y).abs().norm() / y.abs().norm())    # noqa: E731
    assert res(sdc) < 0.2 * res(std), (res(sdc), res(std))


if __name__ == "__main__":
    for fn in (test_standard_and_x0_dc_reproduce_the_bridge_sampler,
               test_with_a_hard_support_standard_and_x0_dc_are_the_dump_sampler,
               test_exact_with_a_hard_support_is_dc_of_the_standard_state,
               test_dc_inv_inverts_dc_and_fixes_consistent_images,
               test_exact_delta_bridge_feeds_the_net_the_standard_trajectory,
               test_state_dc_differs_and_pins_the_measured_data):
        fn()
        print("ok", fn.__name__)
