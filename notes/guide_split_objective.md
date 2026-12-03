# Guide-split prior: a shared latent with sparse contrast-specific residuals

2026-12-03. Draft code: `models/guide_split.py` (`GuideSplitLayer`, `GuideSplitNet`), tests in
`tests/test_guide_split.py`. Nothing is trained yet.

## Why

- **Transfer can't replace the measurement.** The ACS-calibrated contrast transfer nets
  (`scripts/acs_transfer.py`, act_base / act_unet) stop at the same place whatever their size.
  They recover the low-resolution contrast and the guide's major edges, but not fine fat / fascia
  structure. A transfer that did recover it would itself be the reconstruction. So the guide's
  contrast mapping must be a mechanism the net can *partly* rely on, not a stage it trusts.
- **MC-VarNet's split** (Lei et al., ICCV 2023; github.com/lpcccc-cv/MC-VarNet) splits the
  reference into a common part and a reference-only part, `y = c + u`. It updates c from the
  current target estimate, and couples the target to c only. That split is the piece our nets lack.
- **PD/PDFS physics makes the split natural:**
  - PD ≈ W + F (water plus fat);
  - PDFS ≈ W + ε(r)·F, with ε a small residual-fat fraction that varies over space and per scan
    (B0/B1).
  - So water is shared and fat is (mostly) guide-only.
  - PD alone cannot separate water from fat at a pixel (one echo, no chemical-shift encoding). The
    split has to come from context *and* from the target's measurement, which is why it belongs
    inside the reconstruction.

## Objective

Unknowns:
- x: the target image (PDFS);
- g: the guide (PD), fixed (guided recon) or unknown (joint recon);
- s: a shared latent code field (M_s channels at the code grid).

Operators:
- A_t, A_g: per-contrast analysis convs (complex, strided);
- K_t, K_g: maps from the latent into each contrast's code space.

```
min_{x, g, s}   ½‖E_t x − y_t‖²  +  (μ/2)‖E_g g − y_g‖²       data (second: joint recon only)
              + λ_t ‖A_t x − K_t s‖₁                          target-only residual r_t, sparse
              + λ_g ‖A_g g − K_g s‖₁                          guide-only residual r_g (fat), sparse
              + λ_s R(s)                                      prior on the shared latent
```

**The split is implicit:** A_g g = K_g s + r_g and A_t x = K_t s + r_t. Both residuals are L1, so
each contrast may differ from the shared part on a sparse set of codes, however large. MC-VarNet
couples by a squared feature distance, which tolerates large localized differences (a fat septum
present in PD, gone in PDFS) far less well.

**Trust in the guide is the λ's:**
- λ_g → 0: the guide is ignored. The target prior is then the infimal convolution
  min_s λ_t‖A_t x − K_t s‖₁ + λ_s R(s).
- λ_g → ∞: the guide is entirely common (r_g = 0) and the target's codes are predicted from the
  guide's.

**Guided recon** (g = w given): s is pulled by the guide (λ_g term) and by the current target
estimate (λ_t term), so it keeps from w only what is consistent with x. That's MC-VarNet's
measurement-driven split, as a convex sub-problem.

**Joint recon:** symmetric; s is truly shared and each scan's measurement fills in its own
residual. JointLGGS groups the stacked codes jointly instead, without a latent.

### How our nets sit inside it

- **NCSR-LPDS = the r_g = 0 case.** Take s = A_g w (K_g = I, λ_g = ∞) and K_t = the attention
  prediction βΓ_zw. The target term becomes NCSR-LPDS's ‖(I − βΓ_zz) A_t x − βΓ_zw A_g w‖₁, with R
  covering the self-prediction. The split adds one degree of freedom: the guide's codes no longer
  have to be explained in full.
- **LGGS fits through R(s)** as a group-sparsity term with the adjacency built from **s**, not from
  the guide. It then pools by similarity in the shared latent, where PD lookalikes that differ in
  PDFS (fat vs fluid) have been moved into r_g.

### Optional: per-scan contrast calibration in the objective

A fixed K_t cannot follow ε(r). Give it a smooth complex gain field h (per latent channel, low
resolution):

```
λ_t ‖A_t x − K_t (h ⊙ s)‖₁  +  ρ ‖∇h‖²
```

The ACS pins down x's low frequencies, so h is identifiable at low resolution. That embeds the ACS
calibration in the objective with no separately trained transfer net. h also absorbs the smooth
phase difference between the two scans.

## The unrolling (primal-dual, as LPDS)

Write the objective as F(x, g) + G(L u), with u = (x, g, s) and the stacked linear operator

```
L u = ( A_t x − K_t s ,  A_g g − K_g s ,  s )        duals (z_t, z_g, z_s)
```

Its adjoint is L^H z = ( A_t^H z_t ,  A_g^H z_g ,  −K_t^H z_t − K_g^H z_g + z_s ).

One Chambolle–Pock sweep, written as `LPDSLayer` writes it:
- learned B ≈ A^H and K^H ≈ K^H, initialized as the exact adjoints and left untied;
- per-channel steps that may depend on the noise level (`Polynomial`);
- the dual prox of an L1 = clipping (`build_prox(..., dual=True)`).

```
x+ = x − τ_x (E_t^H E_t x − ỹ_t + B_t z_t)
g+ = g − τ_g (E_g^H E_g g − ỹ_g + B_g z_g)                 joint only; μ folded into τ_g
s+ = s − τ_s (z_s − K_t^H z_t − K_g^H z_g)
x̄, ḡ, s̄ = over-relaxed (θ_x, θ_g, θ_s)
z_t+ = clip_{λ_t}( z_t + A_t x̄ − K_t s̄ )
z_g+ = clip_{λ_g}( z_g + A_g ḡ − K_g s̄ )                   guided: ḡ = w, so A_g w is fixed
z_s+ = prox_{R*}( z_s + s̄ )                               first version: clip_{λ_s} (R = L1)
```

**Cold start, from the NCSR end:**
- x = ỹ_t; g = w (guided) or ỹ_g (joint);
- s = K_g^H A_g g, which is A_g g with K_g = I at init: the whole guide starts out shared;
- each dual starts as the prox of its argument (as LPDS does).

**Initialization:**
- A_t = A_g = one random dictionary, spectrally normalized (as JointLPDSLayer);
- B = A^H;
- K_t = K_g = I (M_s = M) and K^H = I;
- λ_g starts larger than λ_t (lean on the guide first);
- layers untied (as LPDS / NCSR-LPDS).

**Delay:** a layer's guide dual z_g first moves s, s moves the target dual z_t, and z_t moves x
in the next sweep. So the guide acts on x two sweeps after its residual is formed (in NCSR-LPDS,
one). The guided test checks gradients accordingly. If depth is short, update s after the duals
within the same sweep (Gauss–Seidel order) to cut a sweep.

**Cost per layer:** the LPDS sweep plus one more analysis/synthesis pair (A_g, B_g; only A_g w
in the guided case) and four 1×1 latent maps. Memory: two more code-sized duals and s.

## Design decisions to make

1. **Latent size M_s.** M_s = M makes the K identity-initializable (the NCSR start). M_s < M forces
   a bottleneck, so less of each contrast fits in the latent and more goes to the residuals.
2. **K_t, K_g: 1×1, small spatial convs, or attention.** 1×1 is a per-pixel contrast map in code
   space (the draft). Attention (NCSR-LPDS's Γ_zw) lets the target's codes be predicted from
   neighbouring latent codes, which tolerates small misregistration and blur.
3. **R(s).** L1 (the draft), group sparsity with adjacency from s (LGGS in the latent), or
   NCSR-style self-prediction in the latent. This choice decides whether nonlocal pooling lives in
   s.
4. **λ's: scalars per layer, per channel, or per pixel.** Per-pixel λ_g is the guide trust map. It
   could be predicted by a tiny net from local ACS-fit statistics (how well w_acs explains x_acs)
   and from the current codes.
5. **The gain field h.** Whether it enters in the first version; how it's parametrized (coarse grid
   upsampled, or a smoothness penalty); per latent channel or shared; and whether it's estimated
   from the ACS once, or updated as a primal variable in every layer.
6. **Scale and ownership degeneracies.** (s, K) → (αs, K/α): unit-norm columns of K, or a
   scale-invariant R. Whether a code goes to s or a residual is set by the λ ratios, so the net
   should start at the guide-is-common end and learn to let go.
7. **Joint recon wiring.** The guide operator E_g comes from the side k-space, with the target's
   coil maps and the guide's mask (as JointLGGS does: `guide_domain = "kspace"`). Also: whether
   the loss includes the guide's reconstruction (JointLGGS's `guide_loss_weight`), and a warm-up
   of independent layers while both images are aliased (JointLGGS's K0).
8. **One guide or several.** The draft takes one. With N_g guide slices, either each gets its own
   residual term against one s, or the guides are stacked.
9. **Complex phase.** K maps are complex, so they can absorb a global phase; a smooth phase
   difference needs h. Alternatively, phase-transport the latent as NCSR-LPDS's attention does.
10. **Which cell first.** Guided recon, NCSR-LPDS's knee R8 g1 `_supp` cell and recipe, against
    NCSR-LPDS and NCSR-LPDS + act_base second guide (job 30483522). Joint recon only after that
    comparison.

## Decisions taken for the first cells (2026-12-03)

Cells `guide_split` and `guide_split_cal` (scripts/make_guided_recon_configs.py), knee R8, one
fully sampled guide, s4_noise-vlow_supp.

- **Hyperparameters from LPDSNet**: K 30, M = M_s 169 (decision 1: no bottleneck, so the start is
  the NCSR end), P 7, s 2, λ_t = λ_s = 1e-3, λ_g = 1e-2, τ 0.5, θ 0. The recipe is the grid's
  (Adam 5e-4, cosine, clip 0.05). Steps are constant (degrees 0), thresholds are
  noise-adaptive (prox_degrees 1), as in LGGS and NCSR-LPDS.
- **K = a 1×1 attention** (decision 2):
  - K_c s = a_c ⊙ W_c(h_c ⊙ s), with W_c a learned 1×1 complex map.
  - The gate is a_c = σ(ρ(|kᴴq| − ½|k|²)/√M_h + b), where q comes from the contrast's current
    code and k from the latent at the same pixel. It is a softmax over {the latent, a sink}.
  - There is one gate per head (k_heads 1), with M_h 32.
  - The gate is computed once per sweep and held fixed within it, so K is linear there. The
    adjoint is Kh = conj(h) ⊙ Wh(a ⊙ ·), with Wh untied after init.
  - ρ0 = 0 and b0 = 4 give a ≈ 0.98 at init.
- **R(s) = LGGS's guided group threshold on the latent** (decision 3):
  - self window 1, guide window 15, M_h 64, dK 5, pidistance, joint softmax;
  - the guide keys are v = Wh_g A_g w (the guide projected into the latent);
  - its W's are tied across layers, as in LGGS.
- **h** (decision 5), in `_cal` only:
  - It is the ratio-image gain `local_gain(w_acs, x_acs, σ 2, ε 0.01)` from this scan's ACS,
    estimated once per forward and avg-pooled onto the code grid.
  - Per layer, h_eff = 1 + β_l(h − 1), with β0 = 1.
  - There is no smoothness penalty; it is not a primal variable. h_g = 1.
- **Speed**: the planar complex conv only. LGGS's planar_state and guided_compile are written for
  LGGSNet / NCSR-LPDS and don't apply here. Timing against LGGS: scripts/bench_guide_split.py.
