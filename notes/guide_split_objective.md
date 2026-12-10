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

### Derivation (to work through)

1. **Split the objective** into a smooth part and terms composed with linear maps:
   - u = (x, g, s), with f(u) = ½‖E_t x − y_t‖² (+ μ/2‖E_g g − y_g‖²);
   - g₁ = λ_t‖·‖₁ on L₁u = A_t x − K_t s, g₂ = λ_g‖·‖₁ on L₂u = A_g g − K_g s, and g₃ = R on
     L₃u = s.

   So min_u f(u) + Σᵢ gᵢ(Lᵢu).
2. **Saddle point.** Write each gᵢ through its conjugate, gᵢ(v) = max_zᵢ ⟨v, zᵢ⟩ − gᵢ*(zᵢ):

   min_u max_z f(u) + ⟨Lu, z⟩ − Σᵢ gᵢ*(zᵢ).

   For λ‖·‖₁ (complex, entrywise modulus), g* is the indicator of {|z_j| ≤ λ}. Check it with
   g*(z) = sup_v Re⟨v, z⟩ − λ|v|.
3. **Primal-dual iteration with an explicit gradient on f** (Condat–Vũ; LPDS's form):

   u⁺ = u − τ(∇f(u) + Lᴴz),  ū = u⁺ + θ(u⁺ − u),  z⁺ = prox_{σg*}(z + σLū).

   - ∇_x f = E_tᴴE_t x − ỹ_t, with ỹ_t = E_tᴴy_t;
   - ∇_s f = 0, since s has no data term;
   - Lᴴz = (A_tᴴz_t, A_gᴴz_g, z_s − K_tᴴz_t − K_gᴴz_g). Verify this from
     ⟨Lu, z⟩ = ⟨u, Lᴴz⟩ term by term.
4. **Dual proxes.** The prox of an indicator is a projection. With σ folded into the learned λ:
   - for the L1 terms, prox_{g*}(v) = v · min(1, λ/|v|), the clip;
   - in general, prox_{g*}(v) = v − prox_g(v) (Moreau, σ = 1). That's `FenchelProx`.
5. **R(s) as a guided group threshold:**
   - R(s) = Σ_j τ_j ξ_j(s), where ξ is s's energy pooled by an adjacency Γ, ξ = W_βᵀ√(Γ|W_α s|²).
   - Γ is held fixed while it's used (built on refresh layers only). With Γ fixed, R is a
     weighted group norm and prox_{R*}(v) = v · min(1, τ/ξ(v)), the group clip.
   - The guide enters only through Γ's guide window, with keys from v_g = Kh_g A_g w.
6. **K as a frozen 1×1 attention.**
   - With the gate a_c = σ(ρ·sim(q_c, s) + b), K_c s = a_c ⊙ W_c(h_c ⊙ s) depends on (x, s), so the
     problem is no longer convex.
   - Freeze a_c at the iterate where it's built (every gate_dK layers), just as Γ is frozen. Then
     K_c is linear.
   - Because a_c is real, its adjoint is Kh_c z = conj(h_c) ⊙ W_cᴴ(a_c ⊙ z). Check
     ⟨a ⊙ W(h ⊙ s), z⟩ = ⟨s, conj(h) ⊙ Wᴴ(a ⊙ z)⟩.
7. **Unrolling.** Replace the exact adjoints by learned untied copies (B_c ≈ A_cᴴ, Wh_c ≈ W_cᴴ,
   equal at init). Learn τ, θ and λ per layer, with λ a polynomial in the noise level σ_n.
8. **Initial latent and gain:**
   - Low-rank start: W = Q (M × M_s, QᴴQ = I) and Wh = Qᴴ. Then
     s₀ = Qᴴ A_g w = argmin_s ‖A_g w − Q s‖₂: the guide's codes projected onto Q's span. The rest
     starts in r_g.
   - Gain: h(r) = argmin_a Σ_r′ G(r − r′)|x_acs(r′) − a w_acs(r′)|² + ε ref |a|², which is
     h = G∗(x_acs conj w_acs) / (G∗|w_acs|² + ε ref) (`local_gain`).
9. **Special case.** λ_g → ∞ forces A_g w = K_g s. With K_g = I this gives s = A_g w and the target
   term ‖A_t x − K_t A_g w‖₁, NCSR-LPDS's guide prediction with K_t in place of βΓ_zw.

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

## Undersampled guides and gate refresh (2026-12-05)

The fully sampled guide puts guide-split level with TGVN (slightly ahead). The case the objective
was built for is an accelerated guide: the μ/2‖E_g g − y_g‖² term lets the net reconstruct g
alongside x, which TGVN does not do.

- **Joint mode under `joint_recon`**:
  - `GuideSplitNet(joint=True)` sets `guide_domain = "kspace"`. The loader passes the guide's
    undersampled side k-space as `guide`.
  - E_g is the target's operator with the mask swapped for the side's sampled columns, the same
    coil maps (as JointLGGSNet).
  - It returns `(x_hat, {"guide_recon": g_hat, "state": state})`.
  - The loss is l(x) + guide_loss_weight · l(g), with g scored against the fully sampled guide.
  - `joint_recon` now honours `use_organ_mask`, so these cells sit on the same _supp protocol as
    the guided ones. The guide uses the target's maps, so it has the same support.
- **Cells**:
  - `guide_split_joint` is guide_split_ms32_dualcdl_gate1 with joint=True and guide_loss_weight 1.
  - Its guided counterpart at the same guide_R is guide_split_ms32_dualcdl_gate1, given the
    zero-filled guide. TGVN's is tgvn_c6_ownmaps.
  - All three run at `GUIDE_ACCELS="2 4"`.
  - The direct cells (no K maps, at widths 64 / 121 / 169) all trained far below
    ms32_dualcdl, so the 1×1 K maps matter. Those runs were cancelled.
- **Gate every layer**:
  - `guide_split_ms32_gate1` and `guide_split_ms32_dualcdl_gate1` set gate_dK = 1. The gates are
    rebuilt at every sweep, with their weights still tied, so the only change is the refresh rate
    (DualCDL's dK 1, applied to K).
  - Expect about 1.49× LGGS per step, against 1.22× at gate_dK 5.
  - gate_dK None (untied per-layer gates, also rebuilt every layer) is the other variant, if tying
    turns out to matter.

## Symmetric keys for joint recon (2026-12-05)

In joint recon both images are degraded, so the guide alone should not key R(s). At 20k steps the
joint runs led TGVN at g2 (+0.23 dB) and tied it at g4, but the lead was shrinking. The 4x guide
recon was flattening near 29 dB, and the validation guide has no k-space centre line, yet that guide
decided which pixels the latent pooled over.

- **`sym_keys`**: R(s) gets two guide-window key branches (3×3 at the DualCDL settings) under the one joint softmax.
  - Target: Wh_t A_t x̄. Guide: Wh_g A_g ḡ.
  - Both already live in the latent, so they share W_phi and W_alpha.
- **Cold start**: s₀ = a_t ⊙ Wh_t A_t x₀ + a_g ⊙ Wh_g A_g g₀, instead of the zero-filled guide's
  projection. a_t and a_g are learned real weights per latent channel (`s0_mix`), both ½ at init, so
  each latent direction learns how far to trust each image at the start, and its scale.
- **Cost**: 0.624 against 0.553 s/step for guide_split_joint (+13%), A100, K 30, 640×368. Peak
  memory 31.4 GB against 27.0.
- **Not changed**: the residual clips. They hold what the other contrast does not explain, so keying
  their grouping on the other contrast would undo the split. It would also add two 169-channel
  attention proxes per layer.
- **Cell**: `guide_split_joint_sym`, which is guide_split_joint plus sym_keys. Run it at g2/g4 next to
  guide_split_joint and TGVN.

## The fused prior: analysis sparsity on x, l1 or l2 similarity (2026-12-10)

The preferred objective now keeps LPDSNet's prior on the target's own codes, whatever the coupling:

    min_{x,s}  ½‖y − E x‖² + λ_x ‖A_t x‖₁ + ρ_t(A_t x − K_t s) + ρ_g(A_g g − K_g s) + τ R(s; g)

with the similarity penalty ρ_c one of
- **l1–l1** (`residual="l1"`, `code_l1=True`): ρ_c = λ_c ‖·‖₁. Mota, Deligiannis & Rodrigues
  (IEEE TIT 63(7), 2017; arXiv 1408.5250): with good side information it needs far fewer
  measurements than l1 alone. Per code, its prox snaps to 0 or exactly to the guide's prediction
  K_t s; a large real difference is pulled by at most λ_t.
- **l1–l2** (`residual="l2"`, `code_l1=True`): ρ_c = (μ_c/2) ‖·‖². MC-VarNet's similarity, the more
  natural one; in Mota's analysis it gains little over l1 alone. Its duals are linear shrinks
  μ/(1+μ), so the only nonlinear steps are the clip on z_x and R(s)'s guided group threshold.

Why keep λ_x: the target keeps a prior known to work (LPDSNet) where the guide explains nothing, and
under l2 coupling it is what keeps the codes sparse against a pull that grows with the mismatch.
In the net, λ_x gets its own clip dual, z_x ← clip_{λ_x}(z_x + A_t x̄), and the x-step reads
B_t(z_t + z_x); joint recon adds λ‖A_g g‖₁ with z_gx. The one-page statement of the objective, the two
proxes and the network is `notes/mcvarnet/guide_split_objective.tex` (PDF beside it).

Experiments (Ms 32, g1, one change per step from guide_split_ms32_dualcdl): `_tied` (K's and A_g
shared across layers, LGGS-style, 2.84M → 1.10M params), `_tied_nogate`, then `_tied_nogate_l1x`
(l1–l1) and `_tied_nogate_l2x` (l1–l2). Earlier l2 cells without λ_x: Ms 169 beat Ms 32 by ~0.2 dB.
