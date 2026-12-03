"""Tests of the NCSR-LPDS prototype (models/ncsr_lpds.py).

    python tests/test_ncsr_lpds.py

Reuses tests/test_guided_recon.py's stubs (old local torch, no LAPACK) and its synthetic paired
knee data for the end-to-end check.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_guided_recon as tg            # noqa: E402  (stubs + paired fixtures)

import torch                              # noqa: E402

from models.ncsr_lpds import (NCSRLPDSLayer, NCSRLPDSNet, NCSRAttention,  # noqa: E402
                              joint_adjacency, window_apply, window_offsets)
from operators import FFT2D, Mask, Sense  # noqa: E402
from operators.identity import Identity  # noqa: E402

torch.manual_seed(0)
CD = torch.complex128


def crandn(*s, dtype=CD):
    return torch.randn(*s, dtype=dtype)


def rand_G(B=2, h=1, K=9, H=6, W=7):
    P = torch.softmax(torch.randn(B, h, K, H, W, dtype=torch.float64), dim=2)
    return P * torch.sgn(crandn(B, h, K, H, W))


# ---------------------------------------------------------------------------------------------
def test_window_apply_adjoint():
    """<Gamma x, y> = <x, Gamma^H y> for a random complex windowed Gamma."""
    offs = window_offsets(3)
    G = rand_G(K=len(offs))
    x, y = crandn(2, 1, 4, 6, 7), crandn(2, 1, 4, 6, 7)
    lhs = (window_apply(G, x, offs).conj() * y).sum()
    rhs = (x.conj() * window_apply(G, y, offs, adjoint=True)).sum()
    assert torch.allclose(lhs, rhs), (lhs, rhs)


def test_window_apply_matches_dense():
    """Against the dense matrix of the periodic window, on a 1-D-flattened grid."""
    offs = window_offsets(3, include_center=False)
    B, h, c, H, W = 1, 1, 2, 4, 5
    G = rand_G(B, h, len(offs), H, W)
    x = crandn(B, h, c, H, W)
    D = torch.zeros(H * W, H * W, dtype=CD)
    for j, (dy, dx) in enumerate(offs):
        for r in range(H * W):
            i = ((r // W + dy) % H) * W + (r % W + dx) % W
            D[r, i] += G[0, 0, j].reshape(-1)[r]
    want = (D @ x[0, 0].reshape(c, -1).T).T.reshape(c, H, W)
    assert torch.allclose(window_apply(G, x, offs)[0, 0], want)
    wantH = (D.conj().T @ x[0, 0].reshape(c, -1).T).T.reshape(c, H, W)
    assert torch.allclose(window_apply(G, x, offs, adjoint=True)[0, 0], wantH)


def test_window_apply_gradcheck():
    offs = window_offsets(3)
    for adj in (False, True):
        G = rand_G(1, 1, len(offs), 4, 5).requires_grad_()
        x = crandn(1, 1, 2, 4, 5).requires_grad_()
        assert torch.autograd.gradcheck(lambda G, x: window_apply(G, x, offs, adj), (G, x),
                                        eps=1e-6, atol=1e-5), adj


def test_joint_adjacency_is_a_complex_row_stochastic_simplex():
    """|Gamma| rows sum to 1 over the self AND guide windows together; every weight is a
    nonnegative weight times a unit phasor."""
    so, go = window_offsets(3, include_center=False), window_offsets(5)
    q, k, kg = crandn(2, 1, 4, 6, 6), crandn(2, 1, 4, 6, 6), crandn(2, 1, 4, 6, 6)
    Gs, Gg = joint_adjacency(q, k, [kg], so, go)
    tot = Gs.abs().sum(2) + Gg.abs().sum(2)
    assert torch.allclose(tot, torch.ones_like(tot)), tot


def test_transport_makes_the_guide_phase_irrelevant():
    """A phase on the guide's keys AND values (here: one per image) leaves Gamma_zw v unchanged:
    the matched value is turned into the query's phase before it is averaged."""
    so, go = window_offsets(3, include_center=False), window_offsets(3)
    q, k, kg, v = (crandn(1, 1, 4, 5, 5) for _ in range(4))
    ph = torch.exp(1j * torch.tensor(1.234, dtype=torch.float64))
    _, G1 = joint_adjacency(q, k, [kg], so, go)
    _, G2 = joint_adjacency(q, k, [kg * ph], so, go)
    a, b = window_apply(G1, v, go), window_apply(G2, v * ph, go)
    assert torch.allclose(a, b), (a - b).abs().max()


def test_window_dot_gradcheck():
    import models.ncsr_lpds as m
    x = torch.randn(1, 20, 3, dtype=torch.float64, requires_grad=True)
    y = torch.randn(1, 20, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, y: m._WindowDot.apply(x, y, 4, 5, 3), (x, y))


def test_leave_one_out_centre_has_zero_weight():
    net = _small_net()
    u = crandn(1, 8, 4, 4, dtype=torch.complex64)
    Gs, Gg = net.attn(u, [crandn(1, 8, 4, 4, dtype=torch.complex64)])
    c = len(net.attn.self_offsets) // 2
    assert net.attn.self_offsets[c] == (0, 0) and float(Gs[:, :, c].abs().max()) == 0.0
    tot = Gs.abs().sum(2) + Gg.abs().sum(2)
    assert torch.allclose(tot, torch.ones_like(tot), atol=1e-5)


def test_fused_path_matches_roll_path():
    """FUSED=True routes Gamma's build and every apply through models/circulant_window.py (its
    torch reference on the CPU: the same code path the triton kernels replace on CUDA); outputs
    and every gradient must match the roll path. 9 code channels -> 18 real: crosses no chunk;
    the chunking is checked separately with _CHUNK = 4."""
    import models.ncsr_lpds as m
    y = crandn(2, 1, 12, 12, dtype=torch.complex64)
    w = crandn(2, 1, 12, 12, dtype=torch.complex64)
    res = {}
    # (fused, chunk, complex kernel): the two-real-pass apply at two chunkings, and the one-pass
    # complex apply (circulant_window.complex_window_apply; its torch reference on the CPU)
    keys = ((False, 128, True), (True, 128, False), (True, 4, False), (True, 128, True))
    for fused, chunk, ck in keys:
        m.FUSED, m._CHUNK, m.COMPLEX_KERNEL = fused, chunk, ck
        try:
            net = _small_net(M=9, Mh=4, window=3, guide_window=5, separate_guide_w=True)
            x, _ = net(y, guide=w)
            x.abs().pow(2).sum().backward()
            res[(fused, chunk, ck)] = (x.detach(), {n: p.grad.clone() for n, p in
                                                    net.named_parameters()
                                                    if p.grad is not None})
        finally:
            m.FUSED, m._CHUNK, m.COMPLEX_KERNEL = "auto", 128, True
    x0, g0 = res[keys[0]]
    for key in keys[1:]:
        x1, g1 = res[key]
        assert torch.allclose(x0, x1, atol=1e-5), (key, (x0 - x1).abs().max())
        assert g0.keys() == g1.keys()
        for n in g0:
            assert torch.allclose(g0[n], g1[n], rtol=1e-4, atol=1e-5), \
                (key, n, (g0[n] - g1[n]).abs().max())


def _small_net(**kw):
    p = dict(K=3, M=8, C=1, P=3, s=2, Mh=4, window=3, guide_window=3, dK=2,
             spectral_init=False)
    p.update(kw)
    torch.manual_seed(0)
    return NCSRLPDSNet(**p)


def test_beta_zero_is_plain_lpds():
    """beta = 0: no centring, no guide -- the sweep is LPDSLayer's with the elementwise clip."""
    from models.lpds import LPDSLayer
    net = _small_net(beta0=0.0)
    y = crandn(1, 1, 8, 8, dtype=torch.complex64)
    w = crandn(1, 1, 8, 8, dtype=torch.complex64)
    state, cache = None, {}
    ref_state, ref_cache = None, {}
    for layer in net.layers:
        ref = LPDSLayer(1, 8, P=3, stride=2, lam0=1e-3, tau0=0.5, theta0=0.0, is_complex=True)
        ref.load_state_dict({k: v for k, v in layer.state_dict().items()
                             if k.startswith(("analysis", "synthesis", "tau", "theta"))},
                            strict=False)
        ref.prox.prox.tau.weight.data.copy_(layer.lam.weight.data)
        state, cache = layer(state, y, [w], net.attn, cache=cache, dK=net.dK)
        ref_state, ref_cache = ref(ref_state, y, cache=ref_cache)
        for a, b in zip(state, ref_state):
            assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


def test_guide_changes_the_output_and_gradients_reach_everything():
    net = _small_net(separate_guide_w=True)
    y = crandn(2, 1, 8, 8, dtype=torch.complex64)
    w = crandn(2, 1, 8, 8, dtype=torch.complex64)
    x1, _ = net(y, guide=w)
    x0, _ = net(y, guide=torch.zeros_like(w) + 1e-3 * crandn(2, 1, 8, 8, dtype=torch.complex64))
    assert (x1 - x0).abs().max() > 1e-4
    x1.abs().pow(2).sum().backward()
    a = net.attn
    for name, p in [("Wtheta", a.Wtheta.conv_imag.weight), ("Wphi", a.Wphi.conv_imag.weight),
                    ("Wphi_g", a.Wphi_g.conv_imag.weight), ("rho", a.rho.weight),
                    ("beta", net.layers[1].beta.weight), ("lam", net.layers[1].lam.weight),
                    ("A_g", net.layers[1].guide_analysis.conv_real.weight)]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, \
            name


def test_complex_w_semi_orthogonal_and_untied_guide_starts_tied():
    """The W's are complex with W W^H = I; separate_guide_w adds W_phi^g only, equal to W_phi at
    init, so the untied net's first forward is the tied net's exactly."""
    tied, untied = _small_net(), _small_net(separate_guide_w=True)
    W = tied.attn.Wtheta.weight.reshape(tied.attn.Mh, tied.M)
    assert W.is_complex() and W.imag.abs().max() > 0
    assert torch.allclose(W @ W.conj().T, torch.eye(tied.attn.Mh, dtype=W.dtype), atol=1e-5)
    assert tied.attn.Wphi_g is None and tied.attn.guide_Wphi is tied.attn.Wphi
    extra = {k for k, _ in untied.named_parameters()} - {k for k, _ in tied.named_parameters()}
    assert extra and all(k.startswith("attn.Wphi_g.") for k in extra), extra
    untied.load_state_dict(tied.state_dict(), strict=False)
    untied.attn.Wphi_g.weight = tied.attn.Wphi.weight      # property setter (set_weight)
    y = crandn(1, 1, 8, 8, dtype=torch.complex64)
    w = crandn(1, 1, 8, 8, dtype=torch.complex64)
    with torch.no_grad():
        assert torch.allclose(tied(y, guide=w)[0], untied(y, guide=w)[0], atol=1e-6)


def test_checkpoint_changes_nothing():
    y = crandn(1, 1, 8, 8, dtype=torch.complex64)
    w = crandn(1, 1, 8, 8, dtype=torch.complex64)
    grads = []
    for ck in (True, False):
        net = _small_net(checkpoint=ck)
        x, _ = net(y, guide=w)
        x.abs().sum().backward()
        grads.append([p.grad.clone() for p in net.parameters() if p.grad is not None])
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-6)


def test_complex_window_apply_is_the_roll_apply_with_its_gradient():
    """circulant_window.complex_window_apply (channel-major complex, one pass): the same map as
    the roll path's _apply / _apply_adjoint, and its hand-written backward passes gradcheck for
    G and x, forward and adjoint (torch reference on the CPU -- the wrapper the kernel uses)."""
    import models.ncsr_lpds as m
    from models import circulant_window as cw
    B, h, c, H, W, win = 2, 1, 5, 6, 7, 3
    offs = window_offsets(win, True)
    G = rand_G(B, h, win * win, H, W)
    x = crandn(B, h, c, H, W)
    for adj in (False, True):
        ref = (m._apply_adjoint if adj else m._apply)(G, x, offs)
        xs = x.reshape(B * h, c, H * W).transpose(1, 2).contiguous()     # channel-last
        got = cw.complex_window_apply(G.reshape(B * h, win * win, H * W), xs, H, W, win, adj)
        assert torch.allclose(got.transpose(1, 2).reshape(ref.shape), ref, atol=1e-12), adj
        Gq = G.reshape(B * h, win * win, H * W).clone().requires_grad_()
        xq = xs.clone().requires_grad_()
        assert torch.autograd.gradcheck(
            lambda g, v: cw.complex_window_apply(g, v, H, W, win, adj), (Gq, xq),
            eps=1e-6, atol=1e-6), adj


def test_checkpoint_layers_changes_nothing():
    """checkpoint_layers: the same output and gradients as the plain loop, on refresh and
    reuse layers (K 5, dK 2), with and without a self window (window 1, leave-one-out: G_self
    is None), on the roll path and the fused path (its CPU reference)."""
    import models.ncsr_lpds as m
    y = crandn(2, 1, 10, 10, dtype=torch.complex64)
    w = crandn(2, 1, 10, 10, dtype=torch.complex64)
    for fused in (False, True):
        for window in (3, 1):
            m.FUSED = fused
            try:
                res = []
                for ckl in (False, True):
                    net = _small_net(K=5, dK=2, M=8, Mh=4, window=window, guide_window=3,
                                     separate_guide_w=True, checkpoint_layers=ckl)
                    x, (_, z) = net(y, guide=w)
                    (x.abs().pow(2).sum() + z.abs().sum()).backward()
                    res.append((x.detach(), {n: p.grad.clone() for n, p in
                                             net.named_parameters() if p.grad is not None}))
            finally:
                m.FUSED = "auto"
            (x0, g0), (x1, g1) = res
            assert torch.allclose(x0, x1, atol=1e-6), (fused, window)
            assert g0.keys() == g1.keys() and len(g0) > 0
            for n in g0:
                assert torch.allclose(g0[n], g1[n], rtol=1e-5, atol=1e-6), \
                    (fused, window, n, (g0[n] - g1[n]).abs().max())


def test_compiled_glue_is_the_eager_sweep():
    """compile_glue on (aot_eager: dynamo + AOTAutograd, the tracing inductor gets, without
    code generation): the fused complex path's glue runs compiled -- every piece traced, none
    fell back -- and the output and every gradient are the eager sweep's. Two heads, so the
    channel-last per-head layout is exercised; with and without layer checkpointing."""
    import models.ncsr_lpds as m
    from models import compile_glue
    y = crandn(2, 1, 10, 10, dtype=torch.complex64)
    w = crandn(2, 1, 10, 10, dtype=torch.complex64)
    for ckl in (False, True):
        res = []
        for mode in (None, "aot_eager"):
            keep = compile_glue.set_mode(mode)
            m.FUSED = True
            try:
                net = _small_net(K=4, dK=2, M=8, Mh=4, nheads=2, window=3, guide_window=3,
                                 separate_guide_w=True, checkpoint_layers=ckl)
                x, (_, z) = net(y, guide=w)
                (x.abs().pow(2).sum() + z.abs().sum()).backward()
                if mode:
                    assert m.glue_active(z) and not compile_glue.fell_back(), \
                        compile_glue.fell_back()
                res.append((x.detach(), {n: p.grad.clone() for n, p in
                                         net.named_parameters() if p.grad is not None}))
            finally:
                compile_glue.set_mode(keep)
                m.FUSED = "auto"
        (x0, g0), (x1, g1) = res
        assert torch.allclose(x0, x1, atol=1e-5), (ckl, (x0 - x1).abs().max())
        assert g0.keys() == g1.keys()
        for n in g0:
            assert torch.allclose(g0[n], g1[n], rtol=1e-4, atol=1e-5), \
                (ckl, n, (g0[n] - g1[n]).abs().max())


def test_full_width_value_maps_start_as_the_original_net():
    """value_channels = M: W_v is unitary at init and W_o = W_v^H, so W_o Gamma W_v = Gamma
    (the weights act on every channel alike, so they commute with any channel mix): the same
    output as the net without the bottleneck, given the same other weights."""
    y = crandn(1, 1, 8, 8, dtype=torch.complex64)
    w = crandn(1, 1, 8, 8, dtype=torch.complex64)
    base = _small_net(M=8, Mh=4, window=3, guide_window=3)
    full = _small_net(M=8, Mh=4, window=3, guide_window=3, value_channels=8)
    missing, unexpected = full.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and set(missing) == {"attn.Wv", "attn.Wo"}, (missing, unexpected)
    with torch.no_grad():
        assert torch.allclose(base(y, guide=w)[0], full(y, guide=w)[0], atol=1e-5)


def test_value_bottleneck_adjoint_is_exact():
    """<K u, z> = <u, K^H z> for K = I - beta W_o Gamma_zz W_v with a real bottleneck (Mv < M),
    on the roll path and on the fused path's channel-last maps."""
    import models.ncsr_lpds as m
    net = _small_net(M=8, Mh=4, window=3, guide_window=3, value_channels=3, beta0=0.7)
    L, A = net.layers[0], net.attn
    with torch.no_grad():
        A.Wo.copy_(crandn(8, 3, dtype=torch.complex64))          # not tied to W_v
    B, H, W = 2, 6, 7
    Gs = rand_G(B, 1, 9, H, W).to(torch.complex64)
    u = crandn(B, 8, H, W, dtype=torch.complex64)
    z = crandn(B, 8, H, W, dtype=torch.complex64)
    beta = L.beta()
    with torch.no_grad():
        lhs = (L._K(u, Gs, A, beta).conj() * z).sum()
        rhs = (u.conj() * L._KH(z, Gs, A, beta)).sum()
        assert abs(complex(lhs - rhs)) < 1e-4 * abs(complex(lhs)), (lhs, rhs)
        # the channel-last maps the fused path uses are the same operators
        g = m._cl_apply(Gs, A.vin_cl(u), A.window, False)
        ref = A.val_out(L._gamma(Gs, A.val_in(u), A, A.self_offsets, A.window))
        assert torch.allclose(A.vout_from_cl(g, B, H, W), ref, atol=1e-5)
        gz = m._cl_apply(Gs, A.vout_h_cl(z, beta), A.window, True)
        assert torch.allclose(z - A.vin_h_from_cl(gz, B, H, W), L._KH(z, Gs, A, beta),
                              atol=1e-5)


def test_bottleneck_and_shared_guide_conv_fast_path_is_the_eager_sweep():
    """For the value bottleneck and / or the shared guide conv: the fused channel-last path
    (eager, and with the compiled dual update) gives the eager roll path's output and every
    gradient, with and without layer checkpointing; the shared conv leaves no per-layer guide
    conv, and gradients reach it and the value maps."""
    import models.ncsr_lpds as m
    from models import compile_glue
    y = crandn(2, 1, 10, 10, dtype=torch.complex64)
    w = crandn(2, 1, 10, 10, dtype=torch.complex64)
    for kw in (dict(value_channels=4), dict(shared_guide_conv=True),
               dict(value_channels=4, shared_guide_conv=True)):
        for ckl in (False, True):
            res = []
            for fused, mode in ((False, None), (True, None), (True, "aot_eager")):
                keep = compile_glue.set_mode(mode)
                m.FUSED = fused
                try:
                    net = _small_net(K=4, dK=2, M=8, Mh=4, window=3, guide_window=3,
                                     separate_guide_w=True, checkpoint_layers=ckl, **kw)
                    x, (_, z) = net(y, guide=w)
                    # a z term that sees z's phase: at init every code sits on the clip
                    # (|z| = lam), so |z| alone carries no gradient. Same draw for every arm
                    # (_small_net reseeds, and the forward draws nothing).
                    cz = crandn(*z.shape, dtype=torch.complex64)
                    (x.abs().pow(2).sum() + (z * cz).real.sum()).backward()
                    if mode:
                        assert not compile_glue.fell_back(), compile_glue.fell_back()
                    res.append((x.detach(), {n: p.grad.clone() for n, p in
                                             net.named_parameters() if p.grad is not None}))
                finally:
                    compile_glue.set_mode(keep)
                    m.FUSED = "auto"
            x0, g0 = res[0]
            for x1, g1 in res[1:]:
                assert torch.allclose(x0, x1, atol=1e-5), (kw, ckl, (x0 - x1).abs().max())
                assert g0.keys() == g1.keys()
                # per tensor: ||dg|| <= 1e-3 ||g|| + 1e-6 max ||g||. The roll and fused paths
                # add in different float32 orders (~1e-4 relative here; bench_ncsr.py sees up to
                # 3e-4 through the softmax on the GPU), and a gradient eight orders below the
                # largest (a last layer's theta: ~1e-6 against ~3e2) is noise either way
                top = max(float(g.norm()) for g in g0.values())
                for n in g0:
                    dg, gn = float((g0[n] - g1[n]).norm()), float(g0[n].norm())
                    assert dg <= 1e-3 * gn + 1e-6 * top, (kw, ckl, n, dg, gn, top)
            if kw.get("shared_guide_conv"):
                assert all(L.guide_analysis is None for L in net.layers)
                assert "guide_analysis.conv_real.weight" in g0, sorted(g0)[:5]
            if kw.get("value_channels"):
                assert "attn.Wv" in g0 and "attn.Wo" in g0


def test_layer_cache_interface_is_the_net_loop():
    """layer.forward (the adjacency in a cache dict) and the net's explicit-G loop agree."""
    net = _small_net(K=5, dK=2)
    y = crandn(1, 1, 8, 8, dtype=torch.complex64)
    w = crandn(1, 1, 8, 8, dtype=torch.complex64)
    with torch.no_grad():
        _, (x_net, z_net) = net(y, guide=w)
        from preprocessing.kspace import kspace_pre_process
        from operators.identity import Identity
        y_t, E, _ = kspace_pre_process(y, Identity(), net.pad_stride)
        guides = net._prep_guides(w, y_t)
        state, cache = None, {}
        for layer in net.layers:
            state, cache = layer(state, y_t, guides, net.attn, E=E, cache=cache, dK=net.dK)
    assert torch.allclose(state[0], x_net, atol=1e-6) and torch.allclose(state[1], z_net,
                                                                       atol=1e-6)


def test_cuda_complex_kernels_match_the_reference():
    """GPU only (skipped elsewhere): the triton _wapply_c / _wdot_c against the torch
    reference, at the knee cell's real width (169 code channels: three channel tiles) on an
    odd grid, forward and adjoint, and the gradients through the wrapper."""
    from models import circulant_window as cw
    if not (torch.cuda.is_available() and cw.HAVE_TRITON):
        print("    (skipped: no CUDA / triton)")
        return
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(3)
    for (B, C, H, W, win) in ((2, 169, 40, 27, 7), (1, 9, 33, 30, 11), (1, 64, 64, 46, 5)):
        K = win * win
        P = torch.softmax(torch.randn(B, K, H * W, generator=g), 1)
        G = (P * torch.sgn(torch.randn(B, K, H * W, dtype=torch.complex64, generator=g))).to(dev)
        x = torch.randn(B, H * W, C, dtype=torch.complex64, generator=g).to(dev)
        d = torch.randn(B, H * W, C, dtype=torch.complex64, generator=g).to(dev)
        for adj in (False, True):
            ref = cw.complex_window_apply_ref(G, x, H, W, win, adj)
            got = cw._launch_apply_c(G, x, H, W, win, adj)
            err = float((got - ref).abs().max() / ref.abs().max())
            assert err < 1e-5, (B, C, H, W, win, adj, err)
        ref = cw.complex_window_dot_ref(x, d, H, W, win)
        got = cw._launch_dot_c(x, d, H, W, win)
        err = float((got - ref).abs().max() / ref.abs().max())
        assert err < 1e-5, ("dot", B, C, H, W, win, err)
        for adj in (False, True):
            outs = []
            for kernel in (True, False):
                keep = cw.FORCE_REFERENCE
                cw.FORCE_REFERENCE = not kernel
                try:
                    Gq, xq = G.clone().requires_grad_(), x.clone().requires_grad_()
                    out = cw.complex_window_apply(Gq.conj(), xq, H, W, win, adj)
                    (out.conj() * d).real.sum().backward()     # lazy-conj inputs and grads
                    outs.append((out.detach(), Gq.grad, xq.grad))
                finally:
                    cw.FORCE_REFERENCE = keep
            for a, b in zip(*outs):
                e = float((a - b).abs().max() / b.abs().max())
                assert e < 1e-5, ("grad", C, win, adj, e)


def test_constant_gamma_fixed_point_minimises_the_ncsr_objective():
    """With Gamma held fixed (dK > K), tied operators and steps inside the primal-dual condition,
    the sweep is Condat-Vu on F(x) = 1/2||x - y||^2 + sum lam |K x - b|, K = (I - beta Gamma_zz) A,
    b = beta Gamma_zw A_g w (Prop. ncsr): its fixed point is F's minimiser, so no direction lowers
    F there. (Convergence alone is not enough: with Gamma in place of Gamma^H in the primal step
    the iteration still settles, at a point some direction improves -- checked.)"""
    net = _small_net(K=1500, dK=10 ** 6, beta0=0.8, tau0=0.2, theta0=1.0, lam0=0.3,
                     spectral_init=True)
    for layer in net.layers[1:]:
        layer.load_state_dict(net.layers[0].state_dict())
    torch.manual_seed(1)
    y = 3 * crandn(1, 1, 8, 8, dtype=torch.complex64)
    w = 3 * crandn(1, 1, 8, 8, dtype=torch.complex64)
    L, A = net.layers[0], net.attn
    with torch.no_grad():
        guides = net._prep_guides(w, y)
        state, cache = None, {}
        for layer in net.layers:
            state, cache = layer(state, y, guides, A, cache=cache, dK=net.dK)
        Gs, Gg = cache["G"][0], list(cache["G"][1:])
        v = [L.guide_analysis(g) for g in guides]
        beta, lam = L.beta(), L.lam()

        def F(x):
            r = L._K(L.analysis(x), Gs, A, beta) - L._offset(Gg, v, A, beta)
            return 0.5 * (x - y).abs().pow(2).sum() + (lam * r.abs()).sum()

        x = state[0]
        f0 = F(x)
        worst = min(float(F(x + 1e-2 * torch.randn_like(x)) - f0) for _ in range(200))
    assert worst > -1e-4, worst


def test_train_recon_end_to_end_on_paired_knee():
    """training/recon.py hands the net its image guide; one epoch trains and validates."""
    import physics.online_smaps as osm
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = tg.make_data(root)
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.full_like(y, tg.C ** -0.5)
        try:
            net = _small_net(K=3, M=8)
            spy = tg.Spy(net)
            wb = tg.run_recon(spy, csv, root, d, online_smaps="espirit")
        finally:
            osm.online_smaps = real
        assert spy.guides and all(g == (1, 1, tg.H, tg.W) for g in spy.guides), spy.guides
        assert torch.isfinite(torch.as_tensor(wb.last("val/psnr")))


def test_build_model_and_generator_cell():
    from models import build_model
    sys.path.insert(0, os.path.join(tg.REPO, "scripts"))
    import make_guided_recon_configs as g
    spec = g.MODELS["ncsr_lpds"]["model"]
    net = build_model({"model": dict(spec, params=dict(spec["params"], K=2, M=8, Mh=4,
                                                       value_channels=4,
                                                       spectral_init=False))})
    assert isinstance(net, NCSRLPDSNet) and net.guided and net.attn.separate_guide_w
    # the cell's speed options (2026-12-01): a value bottleneck and one shared guide conv
    assert spec["params"]["value_channels"] == 32 and spec["params"]["shared_guide_conv"]
    assert net.attn.Mv == 4 and net.guide_analysis is not None
    assert g.MODELS["ncsr_lpds"]["speed"]["training"] == dict(complex_conv="planar",
                                                              guided_compile=True)


# ---- the ACS-calibrated second guide (acs_guide, 2026-12-03) -------------------------------
ACS_T = dict(arch="affine", width=4, levels=2, down=2, hr_width=4, hr_depth=2, sigma=1.0,
             eps=0.01)


def _acs_spec(tmp=None, **kw):
    """An acs_guide spec; with `tmp`, a checkpoint holding a transfer with non-zero heads."""
    from models.contrast_transfer import build_transfer
    spec = dict(params=dict(ACS_T, **kw), acs_lines=4, center_frac=None, ckpt=None)
    if tmp is not None:
        torch.manual_seed(5)
        t = build_transfer(spec["params"])
        for q in t.parameters():
            torch.nn.init.normal_(q, std=0.1)
        spec["ckpt"] = os.path.join(tmp, "act.ckpt")
        torch.save(dict(params=spec["params"], model_state_dict=t.state_dict()), spec["ckpt"])
    return spec


def test_acs_guide_appends_the_transferred_guide_exactly():
    """net(y, w) with acs_guide == the plain net with the same weights on [w, T(w)]; the transfer
    is frozen (no gradient, eval mode through net.train()), gradients reach the rest."""
    with tempfile.TemporaryDirectory() as d:
        spec = _acs_spec(d)
        net = _small_net(shared_guide_conv=True, value_channels=4, separate_guide_w=True,
                         acs_guide=spec)
        plain = _small_net(shared_guide_conv=True, value_channels=4, separate_guide_w=True)
    plain.load_state_dict({k: v for k, v in net.state_dict().items()
                           if not k.startswith("acs_transfer.")})
    y = crandn(2, 1, 10, 10, dtype=torch.complex64)
    w = crandn(2, 1, 10, 10, dtype=torch.complex64)
    net.train()
    assert not net.acs_transfer.training
    tw = net._acs_transferred(y, Identity(), w)
    assert tw.shape == w.shape and tw.abs().max() > 0
    x, _ = net(y, guide=w)
    x_ref, _ = plain(y, guide=[w, tw])
    assert torch.allclose(x, x_ref, atol=1e-6), (x - x_ref).abs().max()
    x1, _ = plain(y, guide=w)
    assert (x - x1).abs().max() > 1e-5                    # the second guide matters
    x.abs().pow(2).sum().backward()
    assert all(q.grad is None for q in net.acs_transfer.parameters())
    assert net.attn.Wphi_g.conv_imag.weight.grad.abs().sum() > 0


def test_acs_guide_state_dict_round_trip_without_the_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        spec = _acs_spec(d)
        net = _small_net(acs_guide=spec)
    spec2 = dict(spec, ckpt=os.path.join("no", "such", "file.ckpt"))   # params only
    net2 = _small_net(acs_guide=spec2)
    net2.load_state_dict(net.state_dict())
    y = crandn(1, 1, 10, 10, dtype=torch.complex64)
    w = crandn(1, 1, 10, 10, dtype=torch.complex64)
    assert torch.equal(net(y, guide=w)[0], net2(y, guide=w)[0])
    try:
        _small_net(acs_guide=_acs_spec(norm="mask"))
    except ValueError:
        pass
    else:
        raise AssertionError("a norm='mask' transfer was accepted")


def test_two_guide_fast_path_is_the_eager_sweep():
    """The cell's options (value bottleneck + shared guide conv + untied guide keys) with TWO
    guides: the fused path, eager and compiled, gives the roll path's output."""
    import models.ncsr_lpds as m
    from models import compile_glue
    y = crandn(2, 1, 10, 10, dtype=torch.complex64)
    gs = [crandn(2, 1, 10, 10, dtype=torch.complex64) for _ in range(2)]
    res = []
    for fused, mode in ((False, None), (True, None), (True, "aot_eager")):
        keep = compile_glue.set_mode(mode)
        m.FUSED = fused
        try:
            net = _small_net(K=4, dK=2, value_channels=4, shared_guide_conv=True,
                             separate_guide_w=True)
            x, _ = net(y, guide=gs)
            x.abs().pow(2).sum().backward()
            res.append((x.detach(), net.guide_analysis.conv_real.weight.grad.clone()))
        finally:
            compile_glue.set_mode(keep)
            m.FUSED = "auto"
    for x1, g1 in res[1:]:
        assert torch.allclose(res[0][0], x1, atol=1e-5), (res[0][0] - x1).abs().max()
        assert (res[0][1] - g1).norm() <= 1e-3 * res[0][1].norm()


def test_acs_guide_trains_end_to_end_on_paired_knee():
    """train_recon with a real SENSE operator: the net appends T(w) from y's ACS and trains."""
    import physics.online_smaps as osm
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as d:
        csv, _ = tg.make_data(root)
        spec = _acs_spec(d)
        real = osm.online_smaps
        osm.online_smaps = lambda y, mask, **kw: torch.full_like(y, tg.C ** -0.5)
        try:
            net = _small_net(K=3, M=8, acs_guide=spec)
            seen = []
            orig = net._acs_transferred
            net._acs_transferred = lambda y, E, g: seen.append(tuple(g.shape)) or orig(y, E, g)
            wb = tg.run_recon(net, csv, root, d, online_smaps="espirit")
        finally:
            osm.online_smaps = real
        assert seen, "the transfer never ran"
        assert torch.isfinite(torch.as_tensor(wb.last("val/psnr")))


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


if __name__ == "__main__":
    main()
