"""Tests of the guide-split net (models/guide_split.py; notes/guide_split_objective.md).

    python tests/test_guide_split.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_guided_recon as tg            # noqa: E402,F401  (stubs for the old local torch)

import torch                              # noqa: E402

from models.guide_split import GuideSplitLayer, GuideSplitNet  # noqa: E402
from operators import FFT2D, Mask, Sense  # noqa: E402

torch.manual_seed(0)
CF = torch.complex64


def crandn(*s):
    return torch.randn(*s, dtype=CF)


def inner(a, b):
    return (a.conj() * b).sum()


def operator(H=32, W=24, C=3, R=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = (torch.rand(1, 1, 1, W, generator=g) < 1.0 / R).float().expand(1, 1, H, W).clone()
    mask[..., W // 2 - 2:W // 2 + 2] = 1.0
    maps = torch.randn(1, C, H, W, dtype=CF, generator=g)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    return Mask(mask) @ FFT2D() @ Sense(maps)


def test_init_adjoints():
    """B = A^H, and Kh = K^H for any fixed gate a and gain h at init (inner-product test)."""
    L = GuideSplitLayer(M=8, Ms=6, P=5, stride=2, joint=True, k_heads=2)
    L.init_filters()
    x, z = crandn(2, 1, 16, 12), crandn(2, 8, 8, 6)
    for A, B in ((L.A_t, L.B_t), (L.A_g, L.B_g)):
        assert torch.allclose(inner(A(x), z), inner(x, B(z)), rtol=1e-4, atol=1e-4)
    s = crandn(2, 6, 8, 6)
    a = torch.rand(2, 2, 8, 6)
    h = 1 + 0.3 * crandn(2, 1, 8, 6)
    for W, Wh in ((L.W_t, L.Wh_t), (L.W_g, L.Wh_g)):
        for hh in (None, h):
            assert torch.allclose(inner(L.K(W, a, s, hh), z), inner(s, L.Kh(Wh, a, z, hh)),
                                  rtol=1e-4, atol=1e-4)


def test_cold_start_shares_whole_guide():
    """s0 = A_g w with Ms = M, and every gate at sigmoid(4) (rho0 = 0): the NCSR end."""
    L = GuideSplitLayer(M=8, P=5, stride=2, prox_kws=dict(Mh=4, guide_window=5))
    L.init_filters()
    y, w = crandn(1, 1, 16, 12), crandn(1, 1, 16, 12)
    (x, g, s, z_t, z_g, z_s), cache = L.cold_start(y, w, cache={})
    assert torch.allclose(s, L.A_g(w), atol=1e-5)
    a = L.gate_g(L.A_g(w), s)
    assert torch.allclose(a, torch.full_like(a, torch.sigmoid(torch.tensor(4.0)).item()))
    assert "Phi" in cache                         # the latent prox built its adjacency


def _check_grads(net, names):
    params = dict(net.named_parameters())
    for n in names:
        p = params[n]
        assert p.grad is not None and p.grad.abs().sum() > 0, n


SMALL = dict(M=8, P=5, s=2, Mh=4, guide_window=5, k_Mh=4)


def test_guided_forward_backward():
    E = operator()
    x_gt = crandn(1, 1, 32, 24)
    y = E.forward(x_gt)
    w = crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=3, preproc="kspace", **SMALL)
    x_hat, state = net(y, guide=w, E=E)
    assert x_hat.shape == x_gt.shape and torch.isfinite(x_hat.abs()).all()
    (x_hat - x_gt).abs().pow(2).mean().backward()
    # the guide's dual reaches x two sweeps later (z_g -> s -> z_t -> x)
    _check_grads(net, ["layers.0.W_t.conv_real.weight", "layers.0.A_g.conv_real.weight",
                       "layers.1.Wh_g.conv_real.weight", "layers.1.A_t.conv_real.weight",
                       "layers.0.gate_t.bias", "layers.0.prox_s.prox.Wtheta.conv.weight"])
    assert net.layers[0].B_g is None
    # R(s)'s transforms are one module across layers
    assert net.layers[2].prox_s.prox.Wtheta is net.layers[0].prox_s.prox.Wtheta
    net.project()


def test_acs_calibrated_forward_backward():
    """acs_cal: the per-scan gain reaches K_t; beta gets a gradient."""
    E = operator()
    x_gt = crandn(1, 1, 32, 24)
    w = crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=3, acs_cal=dict(acs_lines=4, sigma=3.0), **SMALL)
    h = net._acs_gain(E.forward(x_gt), E, w)
    assert h.shape == w.shape and torch.isfinite(h.abs()).all()
    x_hat, _ = net(E.forward(x_gt), guide=w, E=E)
    (x_hat - x_gt).abs().pow(2).mean().backward()
    _check_grads(net, ["layers.0.cal_beta", "layers.0.W_t.conv_real.weight"])


def test_checkpoint_layers_match():
    """checkpoint_layers: the same output and gradients (the prox cache copied per layer, so
    the recompute refreshes the adjacency exactly when the forward did; dK = 2 over K = 5)."""
    E = operator()
    x_gt, w = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    y = E.forward(x_gt)
    res = []
    for ck in (False, True):
        torch.manual_seed(3)
        net = GuideSplitNet(K=5, dK=2, checkpoint_layers=ck, **SMALL)
        x_hat, _ = net(y, guide=w, E=E)
        (x_hat - x_gt).abs().pow(2).mean().backward()
        res.append((x_hat.detach(), {n: p.grad.clone() for n, p in net.named_parameters()
                                     if p.grad is not None}))
    (x0, g0), (x1, g1) = res
    assert torch.allclose(x0, x1, atol=1e-6)
    assert g0.keys() == g1.keys()
    for n in g0:
        assert torch.allclose(g0[n], g1[n], rtol=1e-4, atol=1e-7), n


def test_low_rank_latent():
    """Ms < M: Wh W = I_Ms at init (semi-orthogonal), a direct-key gate, R(s) at Ms channels."""
    E = operator()
    x_gt, w = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=3, **dict(SMALL, k_Mh=None), Ms=4)
    L = net.layers[0]
    W = L.W_t.weight[:, :, 0, 0]
    Wh = L.Wh_t.weight[:, :, 0, 0]
    assert torch.allclose(Wh @ W, torch.eye(4, dtype=CF), atol=1e-5)
    assert L.gate_t.Wk is None and L.prox_s.prox.M == 4
    x_hat, state = net(E.forward(x_gt), guide=w, E=E)
    assert state[2].shape[1] == 4 and state[5].shape[1] == 4
    (x_hat - x_gt).abs().pow(2).mean().backward()
    _check_grads(net, ["layers.0.gate_t.rho", "layers.1.Wh_g.conv_real.weight",
                       "layers.0.W_t.conv_real.weight"])


def _run(net_kws, planar, joint=False, seed=5):
    """(output(s), {param: grad}) under the complex or the planar + compiled glue path."""
    from models import compile_glue
    from models.components import set_complex_mode
    from models.mg_lpds import set_planar_state
    keep = (set_planar_state(None), compile_glue.set_mode(None), set_complex_mode(None))
    set_planar_state(planar)
    compile_glue.set_mode("aot_eager" if planar else None)
    set_complex_mode("planar" if planar else "gauss")
    try:
        torch.manual_seed(seed)
        net = GuideSplitNet(K=4, dK=2, joint=joint, **net_kws)
        E_t, E_g = operator(seed=0), operator(seed=1)
        g = torch.Generator().manual_seed(9)
        x_gt = torch.randn(1, 1, 32, 24, dtype=CF, generator=g)
        w = torch.randn(1, 1, 32, 24, dtype=CF, generator=g)
        if joint:
            out = net(E_t.forward(x_gt), E=E_t, y_g=E_g.forward(w), E_g=E_g)
            outs = (out[0], out[1]["guide_recon"])
        else:
            outs = (net(E_t.forward(x_gt), guide=w, E=E_t)[0],)
        sum((o - t).abs().pow(2).mean() for o, t in zip(outs, (x_gt, w))).backward()
        return ([o.detach() for o in outs],
                {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None})
    finally:
        set_planar_state(keep[0])
        compile_glue.set_mode(keep[1])
        set_complex_mode(keep[2])


def test_planar_compiled_matches_complex():
    """The planar state with the compiled glue is the same map: guided with the ACS gain, two
    gate heads and a low-rank latent; and joint."""
    cases = [(dict(SMALL, k_Mh=None, k_heads=2, acs_cal=dict(acs_lines=4, sigma=3.0)), False),
             (dict(SMALL, Ms=4, k_Mh=None, acs_cal=dict(acs_lines=4, sigma=3.0)), False),
             (dict(SMALL, Ms=4, k_Mh=None, gate_dK=2), False),
             (dict(SMALL, Ms=6), True),
             (dict(SMALL, Ms=6, gate_dK=1, sym_keys=True), True)]
    for kws, joint in cases:
        (o0, g0), (o1, g1) = (_run(kws, p, joint) for p in (False, True))
        for a, b in zip(o0, o1):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-5), (kws, (a - b).abs().max())
        # a compiled piece returns a ZERO gradient where autograd's eager graph has none (the
        # last layer's theta: its over-relaxed iterates reach no output)
        for n in set(g0) ^ set(g1):
            assert float((g0.get(n, g1.get(n))).abs().max()) == 0.0, n
        top = max(float(v.norm()) for v in g0.values())
        for n in set(g0) & set(g1):
            err = float((g0[n] - g1[n]).norm())
            assert err <= 1e-3 * float(g0[n].norm()) + 1e-5 * top, (n, err, float(g0[n].norm()))


def test_speed_paths_are_the_same_map():
    """COMMUTE_GATE (a Wh z for Wh(a z)) and FUSED_DUAL (K s = W(a h s), the dual's argument one
    3-way sum) against both off: the same outputs and gradients, planar and
    complex, with the ACS gain; and the fused dual is the one taken on the planar path."""
    import models.guide_split as gs
    from models.guide_split import GuideSplitLayer
    calls = []
    orig = gs.compile_glue.compiled

    def spy(fn):                                  # which glue the layer asks for
        calls.append(fn.__name__)
        return orig(fn)
    cases = [dict(SMALL, Ms=4, k_Mh=None, gate_dK=2),
             dict(SMALL, Ms=4, k_Mh=None, acs_cal=dict(acs_lines=4, sigma=3.0))]
    keep = (GuideSplitLayer.COMMUTE_GATE, GuideSplitLayer.FUSED_DUAL)
    try:
        gs.compile_glue.compiled = spy
        for kws in cases:
            for planar in (False, True):
                runs = []
                for on in (False, True):
                    GuideSplitLayer.COMMUTE_GATE = GuideSplitLayer.FUSED_DUAL = on
                    calls.clear()
                    runs.append(_run(kws, planar))
                    fused = "_glue_add3" in calls
                    assert fused == (on and planar), (kws, planar, on)
                (o0, g0), (o1, g1) = runs
                assert torch.allclose(o0[0], o1[0], rtol=1e-4, atol=1e-5), (kws, planar)
                top = max(float(v.norm()) for v in g0.values())
                for n in set(g0) & set(g1):
                    err = float((g0[n] - g1[n]).norm())
                    assert err <= 1e-3 * float(g0[n].norm()) + 1e-5 * top, (n, planar, err)
                for n in set(g0) ^ set(g1):
                    assert float((g0.get(n, g1.get(n))).abs().max()) == 0.0, n
    finally:
        gs.compile_glue.compiled = orig
        GuideSplitLayer.COMMUTE_GATE, GuideSplitLayer.FUSED_DUAL = keep


DIRECT = dict(SMALL, Ms=8, k_Mh=None, direct=True, tie_A_g=True, gate_dK=2)


def test_direct_tied_guide_dictionary():
    """direct (no K; M = Ms) with A_g tied: no 1x1 maps, one A_g for every layer, the cold
    start's latent IS A_g w, A_g w formed once per forward, gradients reach the tied A_g; the
    planar + compiled path and checkpointing give the same map."""
    torch.manual_seed(0)
    net = GuideSplitNet(K=4, dK=2, **DIRECT)
    L0 = net.layers[0]
    assert all(m is None for m in (L0.W_t, L0.W_g, L0.Wh_t, L0.Wh_g))
    assert all(layer.A_g is L0.A_g for layer in net.layers)
    assert sum(p.numel() for p in L0.A_g.parameters()) == sum(
        p.numel() for n, p in net.named_parameters() if ".A_g." in n)
    try:
        GuideSplitNet(K=2, **dict(DIRECT, Ms=4))
    except ValueError:
        pass
    else:
        raise AssertionError("direct needs Ms = M")
    E = operator()
    x_gt, w = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    calls = []
    hnd = L0.A_g.register_forward_hook(lambda *a: calls.append(1))
    out, state = net(E.forward(x_gt), guide=w, E=E)
    hnd.remove()
    assert len(calls) == 1, len(calls)                          # once per forward
    (out - x_gt).abs().pow(2).mean().backward()
    assert L0.A_g.conv_real.weight.grad is not None
    assert float(L0.A_g.conv_real.weight.grad.abs().max()) > 0
    # the same map planar + compiled, and checkpointed
    (o0, g0), (o1, g1) = (_run(dict(DIRECT), p) for p in (False, True))
    assert torch.allclose(o0[0], o1[0], rtol=1e-4, atol=1e-5)
    top = max(float(v.norm()) for v in g0.values())
    for n in set(g0) & set(g1):
        assert float((g0[n] - g1[n]).norm()) <= 1e-3 * float(g0[n].norm()) + 1e-5 * top, n
    (o2, g2) = _run(dict(DIRECT, checkpoint_layers=True), False)
    assert torch.allclose(o0[0], o2[0], atol=1e-6)
    for n in g0:
        assert torch.allclose(g0[n], g2[n], atol=1e-6), n


def test_gate_refresh_every_dK():
    """gate_dK: the gates are built on layers 0, 3 (counting the cold start as one), reused in
    between; one gate module for the net; checkpointing still gives the same map."""
    E = operator()
    x_gt, w = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    y = E.forward(x_gt)
    calls = []
    res = []
    for ck in (False, True):
        torch.manual_seed(4)
        net = GuideSplitNet(K=5, gate_dK=3, checkpoint_layers=ck, **dict(SMALL, k_Mh=None, Ms=4))
        assert all(L.gate_t is net.layers[0].gate_t for L in net.layers)
        if not ck:
            net.layers[0].gate_t.register_forward_hook(lambda *a: calls.append(1))
        x_hat, _ = net(y, guide=w, E=E)
        (x_hat - x_gt).abs().pow(2).mean().backward()
        res.append((x_hat.detach(), {n: p.grad.clone() for n, p in net.named_parameters()
                                     if p.grad is not None}))
    # cold start (n 0 -> 1), layers 0, 1 reuse (n 1, 2), layer 2 rebuilds (n 3), 3, 4 reuse
    assert len(calls) == 2, len(calls)
    (x0, g0), (x1, g1) = res
    assert torch.allclose(x0, x1, atol=1e-6)
    for n in g0:
        assert torch.allclose(g0[n], g1[n], rtol=1e-4, atol=1e-7), n
    assert "layers.0.gate_t.rho" in g0


def test_joint_forward_backward():
    E_t, E_g = operator(seed=0), operator(seed=1)
    x_gt, g_gt = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=3, Ms=6, joint=True, preproc="kspace", **SMALL)
    x_hat, extra = net(E_t.forward(x_gt), E=E_t, y_g=E_g.forward(g_gt), E_g=E_g)
    g_hat = extra["guide_recon"]
    assert x_hat.shape == x_gt.shape and g_hat.shape == g_gt.shape
    loss = (x_hat - x_gt).abs().pow(2).mean() + (g_hat - g_gt).abs().pow(2).mean()
    loss.backward()
    _check_grads(net, ["layers.1.B_g.conv_real.weight", "layers.1.A_g.conv_real.weight",
                       "layers.0.W_g.conv_real.weight", "layers.1.A_t.conv_real.weight"])


def test_joint_side_kspace_matches_explicit():
    """joint_recon's wiring: `guide` = the side k-space (the target's maps, its own mask) gives
    the same output as passing (y_g, E_g) explicitly; guide_domain says "kspace"."""
    from models.joint_lggs import JointLGGSNet
    E = operator(seed=0)
    x_gt, g_gt = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    gm = torch.zeros(1, 1, 32, 24)
    gm[..., ::2] = 1.0                                     # the guide at R 2, no ACS
    from operators import FFT2D, Mask
    side = (Mask(gm) @ FFT2D() @ E.ops[-1]).forward(g_gt)       # E.ops[-1]: its Sense
    net = GuideSplitNet(K=2, Ms=6, joint=True, **SMALL)
    assert net.guide_domain == "kspace"
    y = E.forward(x_gt)
    x0, e0 = net(y, guide=side, E=E)
    x1, e1 = net(y, E=E, y_g=side, E_g=JointLGGSNet.guide_operator(E, side))
    assert torch.allclose(x0, x1) and torch.allclose(e0["guide_recon"], e1["guide_recon"])
    assert e0["guide_recon"].shape == g_gt.shape


def test_symmetric_keys():
    """sym_keys: R(s) takes two key maps, the target's Wh_t A_t x and the guide's Wh_g A_g g, and
    the cold start is their learned per-channel combination (s0_mix, 1/2 each at init). Gradients reach Wh_t through the keys; off, the net is as
    before (the prox sees the guide's keys only)."""
    E_t, E_g = operator(seed=0), operator(seed=1)
    x_gt, g_gt = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    y_t, y_g = E_t.forward(x_gt), E_g.forward(g_gt)
    seen = []
    outs = {}
    for sym in (False, True):
        torch.manual_seed(3)
        net = GuideSplitNet(K=3, Ms=6, joint=True, sym_keys=sym, **SMALL)
        L0 = net.layers[0]
        orig = L0.prox_s.forward
        L0.prox_s.forward = lambda z, v, *a, **k: (seen.append((sym, len(v))), orig(z, v, *a, **k))[1]
        x_hat, extra = net(y_t, E=E_t, y_g=y_g, E_g=E_g)
        outs[sym] = x_hat.detach()
        if sym:
            yt, _, _, _ = net._pre(y_t, E_t)
            ygt, _, _, _ = net._pre(y_g, E_g)
            st = L0.Wh_t(L0.A_t(yt))
            sg = L0.Wh_g(L0.A_g(ygt))
            s0, _ = L0.cold_start(yt, ygt, None, None, {}, mix=net.s0_mix)
            assert torch.allclose(s0[2], 0.5 * (st + sg), atol=1e-6)      # 1/2, 1/2 at init
            mix = torch.stack([torch.linspace(0.1, 0.9, 6), torch.linspace(1.2, -0.3, 6)])
            s1, _ = L0.cold_start(yt, ygt, None, None, {}, mix=mix)
            ref = mix[0].view(1, -1, 1, 1) * st + mix[1].view(1, -1, 1, 1) * sg
            assert torch.allclose(s1[2], ref, atol=1e-6)
            loss = (x_hat - x_gt).abs().pow(2).mean() + (extra["guide_recon"] - g_gt).abs().pow(2).mean()
            loss.backward()
            # (the last layer's latent update reaches no output, so its Wh_t has no gradient)
            _check_grads(net, ["layers.0.Wh_t.conv_real.weight", "layers.1.Wh_t.conv_real.weight",
                               "s0_mix"])
        else:
            assert net.s0_mix is None
    assert {n for sym, n in seen if not sym} == {1} and {n for sym, n in seen if sym} == {2}, seen
    assert not torch.allclose(outs[False], outs[True])


def test_guide_logits():
    """guide_logit0: one learned logit per R(s) guide branch (two with sym_keys) and layer, on the
    warm-up schedule (guide_logit0 on layer 0, 0 from layer K // 3); gradients reach them. In the
    prox: the fused merge (offsets on the branches' log-sum-exps) is the gather joint softmax with
    the offsets on the scores, and offsets -> -inf leave the self-only threshold."""
    import torch.nn.functional as F
    from models.circulant_attention import Circulant, _abs2
    from models.circulant_similarity import circulant_similarity_window
    from models.guided_prox import GuidedGroupThreshold, merge_joint

    E_t, E_g = operator(seed=0), operator(seed=1)
    x_gt, g_gt = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    torch.manual_seed(3)
    # dK 1, as the cells: on gather a layer's offsets act where it rebuilds the adjacency
    net = GuideSplitNet(K=6, Ms=6, joint=True, sym_keys=True, guide_logit0=-4.0, dK=1, **SMALL)
    vals = [L.prox_s.prox.guide_logit.detach() for L in net.layers]
    assert all(v.shape == (2, 1) for v in vals)
    assert [float(v[0, 0]) for v in vals] == [-4.0, -2.0, 0.0, 0.0, 0.0, 0.0]
    x_hat, extra = net(E_t.forward(x_gt), E=E_t, y_g=E_g.forward(g_gt), E_g=E_g)
    ((x_hat - x_gt).abs().pow(2).mean() + (extra["guide_recon"] - g_gt).abs().pow(2).mean()).backward()
    _check_grads(net, ["layers.0.prox_s.prox.guide_logit", "layers.1.prox_s.prox.guide_logit"])
    assert GuideSplitNet(K=2, Ms=6, joint=True, **SMALL).layers[0].prox_s.prox.guide_logit is None

    p = GuidedGroupThreshold(6, Mh=4, window=1, guide_window=3, guide_logit_branches=2)
    with torch.no_grad():
        p.guide_logit.copy_(torch.tensor([[1.3], [-0.7]]))
    z, g1, g2 = crandn(1, 6, 7, 7), crandn(1, 6, 7, 7), crandn(1, 6, 7, 7)
    q, ks, kg = p._project_qk(z, [g1, g2], None)
    vs = [_abs2(p.Walpha(z)), _abs2(p._guide_alpha(g1)), _abs2(p._guide_alpha(g2))]
    Phi, Om = p._gather_adjacencies(q, ks, kg, (7, 7))
    want = sum(p.apply_gamma(A, v) for A, v in zip([Phi] + Om, vs))
    qh, outs, lses = p._to_heads(q), [], []
    for k, win, sim, v in ((ks, 1, p.self_sim, vs[0]), (kg[0], 3, p.sim_fun, vs[1]),
                           (kg[1], 3, p.sim_fun, vs[2])):
        sc, col, crow = circulant_similarity_window(sim, qh, p._to_heads(k), win)
        outs.append(p.apply_gamma(Circulant(F.softmax(sc, -1), col, crow, (7, 7), win), v))
        lses.append(torch.logsumexp(sc, -1))
    got = merge_joint(outs, p._offset_lses(lses), p.nheads)
    assert torch.allclose(got, want, rtol=1e-4, atol=1e-6), (got - want).abs().max()
    Phi0, Om0 = p._gather_adjacencies(q, ks, kg, (7, 7), offsets=False)
    plain = sum(p.apply_gamma(A, v) for A, v in zip([Phi0] + Om0, vs))
    assert not torch.allclose(plain, want)                     # the offsets do something
    with torch.no_grad():
        p.guide_logit.fill_(-60.0)
    assert torch.allclose(p(z, [g1, g2], None, {})[0], p(z, None, None, {})[0], atol=1e-5)
    try:
        p(z, [g1], None, {})
    except ValueError as e:
        assert "2 guide branch" in str(e)
    else:
        raise AssertionError("a guide count unlike the offsets' must raise")


def test_guided_ignores_guide_measurement_args():
    """Guided mode: g stays the given guide through every layer."""
    E = operator()
    y, w = E.forward(crandn(1, 1, 32, 24)), crandn(1, 1, 32, 24)
    net = GuideSplitNet(K=2, **SMALL)
    _, state = net(y, guide=w, E=E)
    w_prep = net._prep_guide(w, state[0])
    assert torch.allclose(state[1], w_prep)


def main():
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as e:                                             # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc(limit=6)
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)




def test_learned_smaps_unit_rss_and_acs_phase():
    """LearnedSmaps: complex unit-RSS maps; phase_ref "acs" makes the scan's ACS image combined
    with them real and non-negative (Sljiva's phase_correct); gradients reach the U-Net."""
    from models.learned_smaps import LearnedSmaps
    from operators.fourier import ifftc
    E = operator()
    y = E.forward(crandn(1, 1, 32, 24))
    for source in ("kspace", "acs"):
        sm = LearnedSmaps(chans=4, pools=2, source=source)
        s = sm(y)
        assert s.shape == y.shape and s.is_complex()
        assert torch.allclose(s.abs().pow(2).sum(1), torch.ones(1, 32, 24), atol=1e-4)
        t = (s.conj() * ifftc(sm.acs(y))).sum(1)
        assert t.imag.abs().max() < 1e-4 * t.abs().max() and (t.real > -1e-6).all()
        (s.real.sum() + s.imag.sum()).backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in sm.parameters())
    acs = LearnedSmaps(chans=4, pools=2).acs(y)
    cols = acs.abs().sum((1, 2))[0] > 0
    from physics.online_smaps import acs_line_count
    sampled = y.abs().sum((1, 2))[0] > 0
    n = acs_line_count(sampled)
    assert n >= 4 and int(cols.sum()) == n and bool((sampled | ~cols).all())   # the centre run


def test_joint_learned_maps_replace_both_operators():
    """sens_net: the target's and the guide's coil maps come from the learned estimator (one for
    both scans); gradients reach it through both reconstructions."""
    from models.joint_lggs import JointLGGSNet
    from operators.accessors import get_sensitivity_map
    E = operator(seed=0)
    x_gt, g_gt = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    gm = torch.zeros(1, 1, 32, 24)
    gm[..., ::2] = 1.0
    gm[..., 10:14] = 1.0                                   # the guide's ACS
    side = (Mask(gm) @ FFT2D() @ E.ops[-1]).forward(g_gt)
    y = E.forward(x_gt)
    net = GuideSplitNet(K=2, Ms=6, joint=True, sens_net=dict(chans=4, pools=2), **SMALL)
    seen = []
    orig = net.sens_net.forward
    net.sens_net.forward = lambda k: (seen.append(k), orig(k))[1]
    E_t, E_g, _ = net._learned_operators(y, side, E, JointLGGSNet.guide_operator(E, side))
    assert len(seen) == 2 and seen[0] is y and seen[1] is side
    assert not torch.allclose(get_sensitivity_map(E_t), get_sensitivity_map(E))
    seen.clear()
    x_hat, extra = net(y, guide=side, E=E)
    loss = (x_hat - x_gt).abs().pow(2).mean() + (extra["guide_recon"] - g_gt).abs().pow(2).mean()
    loss.backward()
    assert net.sens_net.unet.unet.down_sample_layers[0].layers[0].weight.grad.abs().sum() > 0
    assert "sens_net=True" in net.extra_repr()


def test_two_stage_frozen_guide_net():
    """guide_net: a pretrained guide net, frozen inside the guided net (its weights in the state
    dict, no gradient, eval mode), reconstructs the guide from the side k-space under the guide's
    own online maps; the net then takes k-space guides."""
    import tempfile
    import physics.online_smaps as osm
    from models import build_model
    block = {"type": "MGLPDSNet", "params": dict(M=8, C=1, P=5, s=2, K=2, is_complex=True,
                                                  preproc="kspace")}
    g_net = build_model({"model": block})
    E = operator(seed=0)
    C = E.ops[-1].smaps.shape[1]
    gm = torch.zeros(1, 1, 32, 24)
    gm[..., ::2] = 1.0
    gm[..., 10:14] = 1.0
    side = (Mask(gm) @ FFT2D() @ E.ops[-1]).forward(crandn(1, 1, 32, 24))
    real = osm.online_smaps
    osm.online_smaps = lambda k, mask, **kw: torch.full_like(k, C ** -0.5)   # no LAPACK here
    try:
        with tempfile.TemporaryDirectory() as d:
            ck = os.path.join(d, "net_bestval.ckpt")
            torch.save({"model_state_dict": g_net.state_dict()}, ck)
            spec = dict(model=block, ckpt=ck, guide_acs_lines=4, online_smaps="espirit",
                        online_smaps_kws={})
            net = GuideSplitNet(K=2, Ms=6, guide_net=spec, **SMALL)
            assert net.guide_domain == "kspace"
            assert all(not p.requires_grad for p in net.guide_net.parameters())
            assert any(k.startswith("guide_net.") for k in net.state_dict())
            net.train()
            assert not net.guide_net.training
            x_gt = crandn(1, 1, 32, 24)
            y = E.forward(x_gt)
            x_hat, _ = net(y, guide=side, E=E)
            (x_hat - x_gt).abs().pow(2).mean().backward()
            assert all(p.grad is None for p in net.guide_net.parameters())
            assert net.layers[0].A_t.conv_real.weight.grad is not None
            # the same as the guided net fed the frozen net's reconstruction as an image guide
            g = net._guide_recon(side, E)
            net.guide_net_ = net.guide_net
            net.guide_net, net.guide_domain = None, "image"
            x_img, _ = net(y, guide=g, E=E)
            assert torch.allclose(x_hat.detach(), x_img.detach(), atol=1e-5)
            try:
                GuideSplitNet(K=2, Ms=6, joint=True, guide_net=spec, **SMALL)
                raise AssertionError("joint + guide_net must fail")
            except ValueError:
                pass
    finally:
        osm.online_smaps = real



def test_guided_learned_maps_form_the_guide_image():
    """Guided sens_net (the g1 control): the net takes the side k-space; the target's operator
    gets the learned maps of y, and the guide image is the side k-space combined with ITS learned
    maps, phase-referenced at the target's ACS width (not the full fully-sampled guide)."""
    from operators.accessors import get_sensitivity_map
    from operators.fourier import ifftc
    E = operator(seed=0)
    x_gt = crandn(1, 1, 32, 24)
    full = (FFT2D() @ E.ops[-1]).forward(crandn(1, 1, 32, 24))      # a fully-sampled guide
    y = E.forward(x_gt)
    net = GuideSplitNet(K=2, Ms=6, sens_net=dict(chans=4, pools=2), **SMALL)
    assert net.guide_domain == "kspace"
    seen = []
    orig = net.sens_net.forward
    net.sens_net.forward = lambda k, acs_lines=None: (seen.append(acs_lines), orig(k, acs_lines))[1]
    E_t, _, g = net._learned_operators(y, full, E, None)
    from physics.online_smaps import acs_line_count
    from models.learned_smaps import sampled_columns
    n_t = acs_line_count(sampled_columns(y))
    assert seen == [None, n_t] and g.shape == x_gt.shape
    s_g = orig(full, n_t)
    assert torch.allclose(g, (s_g.conj() * ifftc(full)).sum(1, keepdim=True), atol=1e-5)
    # the guide is phase-referenced on the target's ACS width: its low-res image is real
    low = (s_g.conj() * ifftc(net.sens_net.acs(full, n_t))).sum(1)
    assert low.imag.abs().max() < 1e-4 * low.abs().max()
    assert not torch.allclose(get_sensitivity_map(E_t), get_sensitivity_map(E))
    x_hat, _ = net(y, guide=full, E=E)
    (x_hat - x_gt).abs().pow(2).mean().backward()
    assert net.sens_net.unet.unet.down_sample_layers[0].layers[0].weight.grad.abs().sum() > 0


def test_l2_residuals():
    """residual="l2": the residual duals a linear shrink whose fixed point is mu r (the gradient of
    (mu/2)||r||^2); the planar path the same map; mu kept >= 0; the default still the clip."""
    from models.guide_split import QuadraticDual
    from models.prox import FenchelProx
    q = QuadraticDual(3, mu0=0.5)
    r = crandn(2, 3, 4, 5)
    z = torch.zeros_like(r)
    for _ in range(200):
        z = q(z + r)[0]
    assert torch.allclose(z, 0.5 * r, atol=1e-5)
    zp = torch.cat([z.real, z.imag], 1)                       # planar [re; im]
    out = q(zp + torch.cat([r.real, r.imag], 1))[0]
    assert torch.allclose(out, torch.cat([z.real, z.imag], 1), atol=1e-5)
    assert isinstance(GuideSplitNet(K=2, **SMALL).layers[0].prox_t, FenchelProx)
    for kws in (dict(SMALL, Ms=4, k_Mh=None, gate_dK=2, residual="l2"),
                dict(SMALL, k_Mh=None, gate_dK=2, residual="l2")):      # Ms = M, K = I at init
        (o0, g0), (o1, g1) = (_run(kws, p) for p in (False, True))
        for a, b in zip(o0, o1):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-5), (kws, (a - b).abs().max())
        assert "layers.0.prox_t.mu.weight" in g0 and float(g0["layers.0.prox_t.mu.weight"].abs().sum()) > 0
        assert float(g0["layers.0.prox_g.mu.weight"].abs().sum()) > 0
    net = GuideSplitNet(K=2, **dict(SMALL, residual="l2"))
    with torch.no_grad():
        net.layers[0].prox_t.mu.weight.fill_(-1.0)
    net.project()
    assert float(net.layers[0].prox_t.mu.weight.min()) == 0.0


def test_code_l1():
    """code_l1: LPDSNet's dual clip on A_t x (and A_g g, joint), the x-step reading
    B_t(z_t + z_x). At a zero threshold z_x stays 0 and the net is the code_l1=False net exactly;
    at the default it changes the output and its threshold learns. Planar = complex."""
    E = operator()
    x_gt, w = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    y = E.forward(x_gt)
    base = dict(SMALL, Ms=8, k_Mh=None, gate_dK=2, residual="l2")
    torch.manual_seed(3)
    off = GuideSplitNet(K=3, **base)
    torch.manual_seed(3)
    on = GuideSplitNet(K=3, code_l1=True, **base)
    missing = on.load_state_dict(off.state_dict(), strict=False)
    assert all(".prox_x." in k for k in missing.missing_keys) and not missing.unexpected_keys
    with torch.no_grad():
        for L in on.layers:
            for p_ in L.prox_x.parameters():
                p_.zero_()
    x0, s0 = off(y, guide=w, E=E)
    x1, s1 = on(y, guide=w, E=E)
    assert len(s0) == 6 and len(s1) == 7 and float(s1[6].abs().max()) == 0.0
    assert torch.allclose(x0, x1, atol=1e-6)
    torch.manual_seed(3)
    on = GuideSplitNet(K=3, code_l1=True, **base)
    x2, s2 = on(y, guide=w, E=E)
    assert float(s2[6].abs().max()) > 0 and not torch.allclose(x0, x2, atol=1e-4)
    (x2 - x_gt).abs().pow(2).mean().backward()
    assert sum(float(p_.grad.abs().sum()) for p_ in on.layers[1].prox_x.parameters()) > 0
    # joint: both images get their dual; planar + compiled glue = complex
    E_g = operator(seed=1)
    jn = GuideSplitNet(K=3, Ms=6, joint=True, code_l1=True, **SMALL)
    xh, extra = jn(E.forward(x_gt), E=E, y_g=E_g.forward(w), E_g=E_g)
    assert len(extra["state"]) == 8
    ((xh - x_gt).abs().pow(2).mean() + (extra["guide_recon"] - w).abs().pow(2).mean()).backward()
    assert sum(float(p_.grad.abs().sum()) for p_ in jn.layers[1].prox_gx.parameters()) > 0
    for kws, joint in ((dict(base, code_l1=True), False),
                       (dict(SMALL, Ms=6, residual="l2", code_l1=True), True)):
        (o0, g0), (o1, g1) = (_run(kws, p, joint) for p in (False, True))
        for a, b in zip(o0, o1):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-5), (kws, (a - b).abs().max())


def test_tied_maps_and_no_gate():
    """tie_K: one W_t, W_g, Wh_t, Wh_g (and tie_A_g one A_g) for every layer, trained; gate=False:
    K s = W s, the same map as a gated net whose gates are pinned at 1 (rho 0, a huge bias), and no
    gate parameters. Planar = complex for the gateless, tied net; and with code_l1 + l2."""
    E = operator()
    x_gt, w = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    y = E.forward(x_gt)
    base = dict(SMALL, Ms=4, k_Mh=None, gate_dK=2, tie_A_g=True)
    torch.manual_seed(4)
    gated = GuideSplitNet(K=3, **base)
    with torch.no_grad():
        for gate in (gated.layers[0].gate_t, gated.layers[0].gate_g):
            gate.rho.zero_()
            gate.bias.fill_(60.0)                      # sigmoid(60) = 1 in float32
    torch.manual_seed(4)
    flat = GuideSplitNet(K=3, gate=False, **base)
    res = flat.load_state_dict(gated.state_dict(), strict=False)
    assert not res.missing_keys and all(".gate_" in k for k in res.unexpected_keys)
    assert not any("gate_" in n for n, _ in flat.named_parameters())
    x0, _ = gated(y, guide=w, E=E)
    x1, _ = flat(y, guide=w, E=E)
    assert torch.allclose(x0, x1, rtol=1e-5, atol=1e-6), (x0 - x1).abs().max()

    tied = GuideSplitNet(K=3, gate=False, tie_K=True, **base)
    L0 = tied.layers[0]
    for L in tied.layers[1:]:
        assert L.W_t is L0.W_t and L.Wh_g is L0.Wh_g and L.A_g is L0.A_g
        assert L.A_t is not L0.A_t                     # the target dictionary stays per layer
    n_tied = sum(p.numel() for p in tied.parameters())
    n_free = sum(p.numel() for p in GuideSplitNet(K=3, gate=False, **base).parameters())
    per_map = 2 * 8 * 4                                # complex M x Ms, M 8, Ms 4
    assert n_free - n_tied == 2 * 4 * per_map         # 4 maps saved on each of the 2 later layers
    xh, _ = tied(y, guide=w, E=E)
    (xh - x_gt).abs().pow(2).mean().backward()
    g_one = L0.W_t.conv_real.weight.grad.clone()
    assert float(g_one.abs().sum()) > 0
    for kws in (dict(base, gate=False, tie_K=True),
                dict(base, gate=False, tie_K=True, residual="l2", code_l1=True)):
        (o0, g0), (o1, g1) = (_run(kws, p) for p in (False, True))
        for a, b in zip(o0, o1):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-5), (kws, (a - b).abs().max())


def test_tie_adjoint():
    """tie_adjoint: each layer's Wh_t, Wh_g is exactly W_t^H, W_g^H of THAT layer (K stays per
    layer), complex and planar; no parameters or state_dict entries of its own; the same net as an
    untied one whose learned adjoints are set to W^H; planar = complex, guided and joint."""
    from models.guide_split import AdjointConv1x1
    L = GuideSplitLayer(M=8, Ms=6, P=5, stride=2, joint=True, k_heads=2, tie_adjoint=True)
    L.init_filters()
    with torch.no_grad():                                   # off the semi-orthogonal init
        for W in (L.W_t, L.W_g):
            W.weight = crandn(8, 6, 1, 1)
    s, z = crandn(2, 6, 8, 6), crandn(2, 8, 8, 6)
    for W, Wh in ((L.W_t, L.Wh_t), (L.W_g, L.Wh_g)):
        assert isinstance(Wh, AdjointConv1x1) and Wh.fwd is W
        assert torch.allclose(inner(W(s), z), inner(s, Wh(z)), rtol=1e-4, atol=1e-4)
        zp = torch.cat((z.real, z.imag), dim=1)             # planar in, planar out
        out = Wh(zp)
        assert torch.allclose(torch.complex(out[:, :6], out[:, 6:]), Wh(z), atol=1e-5)
        assert torch.allclose(Wh.weight[:, :, 0, 0], W.weight[:, :, 0, 0].T.conj())

    base = dict(SMALL, Ms=4, k_Mh=None, gate_dK=2)
    torch.manual_seed(7)
    tied = GuideSplitNet(K=3, tie_adjoint=True, **base)
    for k, Lk in enumerate(tied.layers):                   # deepcopy kept each layer's own W
        assert Lk.Wh_t.fwd is Lk.W_t and Lk.Wh_g.fwd is Lk.W_g
        if k:
            assert Lk.W_t is not tied.layers[0].W_t
    assert not any(".Wh_" in n for n in tied.state_dict())
    free = GuideSplitNet(K=3, **base)
    n_t, n_f = (sum(p.numel() for p in m.parameters()) for m in (tied, free))
    assert n_f - n_t == 3 * 2 * (2 * 8 * 4)                # 2 complex 8 x 4 maps per layer
    res = free.load_state_dict(tied.state_dict(), strict=False)
    assert not res.unexpected_keys and all(".Wh_" in k for k in res.missing_keys)
    with torch.no_grad():
        for Lf, Lt in zip(free.layers, tied.layers):
            for Wh, W in ((Lf.Wh_t, Lt.W_t), (Lf.Wh_g, Lt.W_g)):
                Wh.weight = W.weight.transpose(0, 1).conj()
    E = operator()
    x_gt, w = crandn(1, 1, 32, 24), crandn(1, 1, 32, 24)
    y = E.forward(x_gt)
    xt, _ = tied(y, guide=w, E=E)
    xf, _ = free(y, guide=w, E=E)
    assert torch.allclose(xt, xf, rtol=1e-5, atol=1e-6), (xt - xf).abs().max()
    (xt - x_gt).abs().pow(2).mean().backward()
    assert float(tied.layers[1].W_t.conv_real.weight.grad.abs().sum()) > 0

    for kws, joint in ((dict(SMALL, Ms=4, k_Mh=None, tie_adjoint=True), False),
                       (dict(SMALL, Ms=6, tie_adjoint=True, residual="l2"), True)):
        (o0, g0), (o1, g1) = (_run(kws, p, joint) for p in (False, True))
        for a, b in zip(o0, o1):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-5), (kws, (a - b).abs().max())
        for n in set(g0) ^ set(g1):                         # compiled glue: zero, not None
            assert float((g0.get(n, g1.get(n))).abs().max()) == 0.0, n
        top = max(float(v.norm()) for v in g0.values())
        for n in set(g0) & set(g1):
            err = float((g0[n] - g1[n]).norm())
            assert err <= 1e-3 * float(g0[n].norm()) + 1e-5 * top, (n, err, float(g0[n].norm()))


def test_wide_latent_starts_with_the_whole_guide_shared():
    """Ms > M: K K^H = I at init, so K s0 = A_g w as at Ms = M, and no latent channel starts dead;
    the net runs and every latent channel of K gets a gradient."""
    M, Ms = 6, 13
    for tie_adjoint in (True, False):
        torch.manual_seed(0)
        layer = GuideSplitLayer(M, Ms, P=3, stride=2, k_Mh=None, tie_adjoint=tie_adjoint,
                                prox_kws=dict(Mh=4, guide_window=3))
        layer.init_filters()
        W, Wh = layer.W_g.weight[:, :, 0, 0], layer.Wh_g.weight[:, :, 0, 0]
        assert W.shape == (M, Ms) and Wh.shape == (Ms, M)
        assert torch.allclose(Wh, W.conj().T, atol=1e-6)
        assert torch.allclose(W @ Wh, torch.eye(M, dtype=W.dtype), atol=1e-5)
        code = torch.randn(1, M, 8, 8, dtype=torch.complex64)
        assert torch.allclose(layer.W_g(layer.Wh_g(code)), code, atol=1e-5)
        layer.W_g(layer.Wh_g(code)).abs().pow(2).sum().backward()
        assert (layer.W_g.conv_real.weight.grad.abs().sum((0, 2, 3)) > 0).all()


if __name__ == "__main__":
    main()
