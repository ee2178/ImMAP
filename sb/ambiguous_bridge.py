"""
The AMBIGUOUS-SPACE BRIDGE (2026-12-01): an I2SB bridge that moves only where the data cannot
decide, for a FIXED delta -- and the samplers that run a trained regressor along it.

With unit-norm maps E^H E has eigenvalues s_i^2 in [0, 1]. Let

    G   = (I + E^H E / delta^2)^-1          eigenvalues a_i = delta^2 / (delta^2 + s_i^2)
    DC(v)     = argmin_x ||y - E x||^2 + delta^2 ||x - v||^2 = G v + G E^H y / delta^2
    DC^-1(x)  = x + E^H (E x - y) / delta^2                  (exact: one E^H E, no CG)

DC is sb/i2sb_recon.py::cg_data_consistency at lam = delta^2, and G is TGVN's trust projector.
A Brownian reference process with diffusion G (dX = sqrt(beta) G dW), bridged between x0 and
DC(x1), has the states

    x_t^delta = DC(x_t)          x_t the ORDINARY bridge state between x0 and x1

(DC(x0) = x0 when E^H y = E^H E x0: noise-free, consistent maps). Per eigen-direction i,
x_t^delta_i = (1 - a_i) d_i + a_i x_t,i with d_i the data value: determined directions (a_i ~ 0)
sit at the data for every t, with no noise; ambiguous ones (a_i ~ 1) follow the ordinary bridge.

SAMPLERS, all I2SB's "ddpm" posterior (sb/base.py::reverse_sample) on the same grid and noise draws:

  "standard"  the ordinary sampler:  x <- a x0_hat + b x + noise,  x0_hat = f(x)
  "exact"     the delta-bridge with a net trained on ORDINARY states:
                  u = DC^-1(x^delta);  x0_hat = f(u);  u' = a x0_hat + b u + noise;  x^delta' = DC(u')
              Because DC^-1(DC(u')) = u', the u-trajectory IS the standard one: the only change is
              the returned state, DC(u_0). A correctness check, not a new method.
  "state_dc"  the delta-bridge WITHOUT the map back (heuristic for a net trained on ordinary
              states; principled only for a net trained on x_t^delta):
                  x0_hat = f(x^delta);  x^delta' = DC(a x0_hat + b x^delta + noise)
              every step pulls the determined directions to the data; the net sees states cleaner
              than its training inputs there.
  "x0_dc"     I2SB-Recon: the standard state, the CG step on every prediction (lam_x0), as
              i2sb_recon_sample with dc_iters > 0.

A run with a hard support (SUPPORT_MASK=1) is sampled as the dump samples it: every x0 prediction
times the support (ambiguous_sample's `support`); without it, "standard" is NOT the dump's sampler.

The start is x1 for "standard" / "x0_dc" and DC(x1) for the delta samplers. The net is queried as
the bridge sampler queries it (predict_x0_recon: std_fwd of the step, the ORIGINAL x1 -- a cond_x1
net was trained with it --, y, E, sigma_n, the guide).
"""

from __future__ import annotations

import torch

from sb.base import _per_sample, n_steps, space_indices
from sb.i2sb_recon import cg_data_consistency, predict_x0_recon

SAMPLERS = ("standard", "exact", "state_dc", "x0_dc")


def dc(v, y, E, delta2, iters):
    """DC(v) = argmin ||y - E x||^2 + delta2 ||x - v||^2, `iters` CG steps from v."""
    return cg_data_consistency(v, y, E, float(delta2), int(iters))


def dc_inv(x, y, E, delta2):
    """DC^-1(x) = x + E^H (E x - y) / delta2 -- exact, the inverse of the EXACT solve."""
    return x + E.adjoint(E.forward(x) - y) / float(delta2)


def ambiguity(E, shape, delta2, n_iter=60, device="cpu", dtype=torch.complex64, seed=0):
    """(s_max^2, a_min): the largest eigenvalue of E^H E (power method) and the smallest weight
    a_i = delta2 / (delta2 + s_i^2) it implies -- how much of the bridge even the best-measured
    direction keeps at this delta2."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(shape, generator=g).to(device=device, dtype=dtype)
    for _ in range(n_iter):
        v = E.adjoint(E.forward(v))
        v = v / v.abs().pow(2).sum().sqrt().clamp_min(1e-30)
    s2 = float((v.conj() * E.adjoint(E.forward(v))).sum().real)
    return s2, float(delta2) / (float(delta2) + s2)


@torch.no_grad()
def ambiguous_sample(net, y, E, sched, x1, mode="standard", delta2=0.1, dc_iters=30,
                     lam_x0=2.0, x0_iters=7, nfe=None, sigma_n=None, guide=None,
                     noise_scale=None, support=None, support_state=False, trace=None):
    """One sampler of SAMPLERS over the bridge grid; -> (recon, x0_hat at the last step, state).

    `delta2`, `dc_iters`: the delta-bridge's DC (exact / state_dc). `lam_x0`, `x0_iters`: the CG
    on each prediction (x0_dc). The noise comes from torch's global RNG, drawn in the same order
    and shapes as reverse_sample's, so a fixed seed gives every mode the same draws. `trace` (a
    list): one dict per evaluation, {"step", "state" (what the net saw), "x0_hat"}, on the CPU.

    `support` (B, 1, H, W), 0/1: the run's HARD SUPPORT, as i2sb_recon_sample applies it (the
    dump's sampler): every x0 prediction is multiplied by it (after x0_dc's CG), and so is the
    recon; with `support_state`, the start and every updated state too (in the delta modes the
    state BEFORE its DC, so `exact` still replays the standard trajectory). `state` is the last
    state before the support is applied to it -- what `exact` returns DC of."""
    if mode not in SAMPLERS:
        raise ValueError(f"mode {mode!r} not in {SAMPLERS}")
    device = sched.std_fwd.device
    N = n_steps(sched)
    nfe = nfe or N - 1
    steps = space_indices(N, nfe + 1)
    x1 = x1.to(device)
    kappa = 1.0 if noise_scale is None else _per_sample(noise_scale, x1.shape[0],
                                                        x1.shape[1:], x1.real)
    sup = None if support is None else support.to(device=device, dtype=x1.real.dtype)
    post = (lambda v: v * sup) if (sup is not None and support_state) else (lambda v: v)
    delta_mode = mode in ("exact", "state_dc")
    x = dc(post(x1), y, E, delta2, dc_iters) if delta_mode else post(x1.clone())
    x0_hat = None
    for n, p in zip(steps[1:][::-1], steps[:-1][::-1]):
        u = dc_inv(x, y, E, delta2) if mode == "exact" else x            # what the net sees
        step_t = torch.full((x1.shape[0],), n, device=device, dtype=torch.long)
        sigma = sched.std_fwd[step_t].reshape(-1, *([1] * (x1.dim() - 1)))
        x0_hat = predict_x0_recon(net, u, sigma, x1=x1, y=y, E=E, sigma_n=sigma_n, guide=guide)
        if mode == "x0_dc":
            x0_hat = cg_data_consistency(x0_hat, y, E, float(lam_x0), int(x0_iters))
        if sup is not None:
            x0_hat = x0_hat * sup
        if trace is not None:
            trace.append(dict(step=int(n), state=u.detach().cpu(), x0_hat=x0_hat.detach().cpu()))
        sn2, sp2 = sched.std_fwd[n] ** 2, sched.std_fwd[p] ** 2
        a, b = (sn2 - sp2) / sn2, sp2 / sn2
        u = a * x0_hat + b * u
        if p > 0:
            u = u + kappa * (sp2 * (sn2 - sp2) / sn2).sqrt() * torch.randn_like(u)
        u = post(u)
        x = dc(u, y, E, delta2, dc_iters) if delta_mode else u
    return (x if sup is None else x * sup), x0_hat, x
