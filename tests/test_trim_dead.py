"""trim_dead (2026-12-11): the steps an unrolled net's output never reads are skipped and their
parameters demoted to buffers -- the output, the gradients and the checkpoint keys unchanged.

    python tests/test_trim_dead.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_guided_recon as tg            # noqa: E402,F401  (stubs for the old local torch)

import torch                              # noqa: E402

from test_guide_split import SMALL, operator  # noqa: E402

CF = torch.complex64


def _modes(planar):
    from models import compile_glue
    from models.components import set_complex_mode
    from models.mg_lpds import set_planar_state
    keep = (set_planar_state(None), compile_glue.set_mode(None), set_complex_mode(None))
    set_planar_state(planar)
    compile_glue.set_mode("aot_eager" if planar else None)
    set_complex_mode("planar" if planar else "gauss")
    return keep


def _restore(keep):
    from models import compile_glue
    from models.components import set_complex_mode
    from models.mg_lpds import set_planar_state
    set_planar_state(keep[0])
    compile_glue.set_mode(keep[1])
    set_complex_mode(keep[2])


def _data(seed=9):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, 1, 32, 24, dtype=CF, generator=g),
            torch.randn(1, 1, 32, 24, dtype=CF, generator=g))


def _run(build, call, planar=False):
    keep = _modes(planar)
    try:
        torch.manual_seed(3)
        net = build()
        outs = call(net)
        sum(o.abs().pow(2).mean() for o in outs).backward()
        grads = {n: (None if p.grad is None else p.grad.clone())
                 for n, p in net.named_parameters()}
        return net, [o.detach() for o in outs], grads
    finally:
        _restore(keep)


def _compare(build_full, build_trim, call, planar=False, expect_cut=True):
    full, out_f, g_f = _run(build_full, call, planar)
    trim, out_t, g_t = _run(build_trim, call, planar)
    for a, b in zip(out_f, out_t):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), (a - b).abs().max()
    # every parameter the trimmed net keeps gets the full net's gradient (None where the full net
    # gives None: R(s)'s rho on a layer that reuses the adjacency, cal_beta without acs_cal, ...)
    for n, g in g_t.items():
        if g_f[n] is None:
            assert g is None, f"{n}: no gradient in the full net, one in the trimmed"
            continue
        assert g is not None and torch.allclose(g, g_f[n], rtol=1e-4, atol=1e-6), n
    # and what it dropped got none in the full net
    for n in set(g_f) - set(g_t):
        assert g_f[n] is None or not torch.any(g_f[n] != 0), f"{n} was demoted but trains"
    n_f = sum(p.numel() for p in full.parameters())
    n_t = sum(p.numel() for p in trim.parameters())
    assert (n_t < n_f) if expect_cut else (n_t <= n_f), (n_t, n_f)
    # one checkpoint format: either net loads the other's state dict, strictly
    assert set(full.state_dict()) == set(trim.state_dict())
    full.load_state_dict(trim.state_dict())
    trim.load_state_dict(full.state_dict())
    return full, trim


def _gs(trim, **kws):
    from models.guide_split import GuideSplitNet
    return lambda: GuideSplitNet(**dict(dict(K=5, dK=2, **SMALL), **kws), trim_dead=trim)


def _gs_call(joint=False):
    E_t, E_g = operator(seed=0), operator(seed=1)
    x_gt, w = _data()

    def call(net):
        if joint:
            out = net(E_t.forward(x_gt), E=E_t, y_g=E_g.forward(w), E_g=E_g)
            return out[0], out[1]["guide_recon"]
        return (net(E_t.forward(x_gt), guide=w, E=E_t)[0],)
    return call


def test_guide_split_trim():
    """Guided and joint, untied / adjoint-tied / tie_K / no gate, complex and planar."""
    for kws in (dict(), dict(Ms=4), dict(Ms=4, tie_adjoint=True), dict(Ms=4, tie_K=True),
                dict(Ms=4, gate=False, tie_A_g=True)):
        for planar in (False, True):
            _compare(_gs(False, **kws), _gs(True, **kws), _gs_call(), planar)
    for planar in (False, True):
        _compare(_gs(False, joint=True, Ms=4), _gs(True, joint=True, Ms=4),
                 _gs_call(joint=True), planar)


def test_guide_split_trim_marks_and_cuts():
    """The last sweep is primal-only, the one before skips z_s / z_g; their K's and proxes are
    buffers -- and a shared map (tie_K) stays a parameter."""
    from models.guide_split import GuideSplitNet
    net = GuideSplitNet(K=5, Ms=4, trim_dead=True, **SMALL)
    assert [L.tail for L in net.layers] == [0, 0, 0, 1, 2]
    names = dict(net.named_parameters())
    for n in ("layers.4.A_t.conv_real.weight", "layers.4.W_t.conv_real.weight",
              "layers.4.prox_t.prox.tau.weight", "layers.3.W_g.conv_real.weight",
              "layers.3.prox_g.prox.tau.weight"):
        assert n not in names and n in net.state_dict(), n
    for n in ("layers.4.B_t.conv_real.weight", "layers.4.tau_x.weight",
              "layers.3.W_t.conv_real.weight", "layers.3.Wh_g.conv_real.weight"):
        assert n in names, n
    tied = GuideSplitNet(K=5, Ms=4, tie_K=True, trim_dead=True, **SMALL)
    assert tied.layers[4].W_t.conv_real.weight is tied.layers[0].W_t.conv_real.weight
    assert any(p is tied.layers[0].W_t.conv_real.weight for p in tied.parameters())


def test_guide_split_trim_checkpointed():
    _compare(_gs(False, Ms=4, checkpoint_layers=True), _gs(True, Ms=4, checkpoint_layers=True),
             _gs_call())


def _lggs(trim, **kws):
    from models.guided_lpds import LGGSNet
    return lambda: LGGSNet(**dict(dict(K=4, M=8, P=3, s=2, Mh=4, guide_window=3, dK=2,
                                       attn_backend="gather"), **kws), trim_dead=trim)


def test_lggs_trim():
    E = operator()
    x_gt, w = _data()

    def call(net):
        return (net(E.forward(x_gt), guide=w, E=E)[0],)
    for kws in (dict(), dict(z_init="zero")):
        for planar in (False, True):
            _compare(_lggs(False, **kws), _lggs(True, **kws), call, planar)
    net = _lggs(True)()
    assert net.layers[-1].primal_only and not net.layers[0].primal_only
    names = dict(net.named_parameters())
    assert "layers.3.analysis.conv_real.weight" not in names          # the last dual step
    assert "layers.0.synthesis.conv_real.weight" not in names         # the cold start's primal
    assert "layers.1.synthesis.conv_real.weight" in names
    z0 = _lggs(True, z_init="zero")()                                 # no cold start: layer 0
    assert "layers.0.synthesis.conv_real.weight" in dict(z0.named_parameters())  # sweeps


def test_lggs_trim_refuses_warm_start():
    E = operator()
    x_gt, w = _data()
    net = _lggs(True)()
    y = E.forward(x_gt)
    _, state = net(y, guide=w, E=E)
    try:
        net(y, guide=w, E=E, state=state)
    except ValueError:
        pass
    else:
        raise AssertionError("a trimmed cold-start net must refuse a full warm start")


def test_plain_lpds_trim():
    from models.mg_lpds import MGLPDSNet
    E = operator()
    x_gt, _ = _data()

    def build(trim):
        return lambda: MGLPDSNet(K=6, M=4, C=1, P=5, s=2, preproc="kspace", trim_dead=trim)

    def call(net):
        return (net(E.forward(x_gt), E=E)[0],)
    for planar in (False, True):
        _compare(build(False), build(True), call, planar)


def test_joint_lggs_trim():
    from models.joint_lggs import JointLGGSNet
    E = operator()
    x_gt, w = _data()

    def build(trim):
        return lambda: JointLGGSNet(K=4, K0=2, M=8, P=3, s=2, Mh=4, window=3, dK=2,
                                    attn_backend="gather", trim_dead=trim)

    def call(net):
        x_hat, extra = net(E.forward(x_gt), E=E, guide=E.forward(w))
        return x_hat, extra["guide_recon"]
    for planar in (False, True):
        _compare(build(False), build(True), call, planar)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
