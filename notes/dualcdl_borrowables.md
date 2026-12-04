# What to borrow from the DualCDL repo

2026-12-03. A read of `~/Desktop/DualCDL` (its unrolled LPDSNet / CDLNet / DualCDL, the group prior and LGGS,
the multigrid models, the attention and fused-layer kernels, the MRI code and the notes) against our
implementations. Nothing here is implemented yet; it is the to-do list for a later session.

Where things live there:
- `code/models.py` (`Unrolled`: the three families, thresholds, constraints, the forward loop)
- `code/group.py` (`GroupPrior`, `NCSRPrior`; LGGS's guided joint softmax)
- `code/mgmodels.py` (pyramids, `MGLPDSNet`)
- `code/circatt*.py` (flash circulant attention: CPU, Metal, Triton), `code/polyfused*.py` (fused layers)
- `code/mri/{unroll,ops,mc_unroll,train_mc}.py` (MRI unrolls, the fast SENSE operator, joint LGGS)
- notes: `group/lggs.tex`, `group/lggs_speed.tex`, `tgvn/{tgvn,runs}.tex`, `defaults/defaults.tex`, `spl/dropin.tex`

## Results that bear on ours

- **LGGS uses the guide as well as TGVN does; the gap left is the backbone** (`tgvn/runs.tex`, results
  section, TGVN's brain setup B1). The guide lifts LPDSNet by 9.0 / 8.0 / 7.7 SSIM points at epochs
  4 / 10 / 20, and lifts E2E-VarNet by 9.0 / 7.6 / 6.9. LGGS-LPDSNet still trails TGVN by 1.7 at epoch 20.
  Their logs show LPDSNet underfitting: 1.0M parameters and 3.3x less compute than E2E-VarNet. The notes
  also say that compute-matched CDL nets tie the VarNet on the fastMRI knee at 8x with 15 coils
  (`spl/dropin.tex`, PD campaign). So our "guided nets barely beat LPDSNet" may be capacity and recipe,
  not how the guide enters.
- **Their LGGS is TGVN's / LGGS.jl's setting:** self window 1, a 3x3 guide window over 3 guide slices,
  phase-invariant similarity, complex projections, a fixed temperature. Our main LGGS cells use 15x15 over
  one slice (about 8x the attention work); our `lggs_paper` cell already has 3 / 3.

## Speedups

1. **Fast SENSE normal operator** (`code/mri/ops.py::SenseOp`). With a column mask the readout FFT
   cancels in A^H A, so it needs 1-D FFTs along W only. The centring shifts also move off the C coil
   images onto one image: take ifftshift of the maps and mask once, and run CG in the shifted coordinates.
   The same operator to float rounding.
   - **Ours:** `E.gram(x)` runs full 2-D centred FFTs with shifts on every coil image, every call.
   - **Where it pays:** every LPDS / LGGS / NCSR layer's data step, I2SB's CG, TGVN's trust CG.
   - **Plan:** a fused `gram` override on the Mask @ FFT2D @ Sense composite when the mask is a column
     mask.
   - **Verdict:** safe; do it. DONE 2026-12-04 (see Timings below).
2. **Skip LPDS's last dual update** (`code/models.py`, the lpds loop: `if k < K_eval - 1`).
   - **Ours:** `LGGSNet` runs every layer in full, including the last layer's dual update and prox
     (attention included). The output never uses it, and `tests/test_guided_recon.py`
     (`test_lggs_separate_guide_transforms`) notes its weights get no gradient.
   - **Saves:** about 1/K of the prox cost.
   - **Caveat:** callers that warm-start from the returned `z` (`LGGSNet` returns `(x_hat, (x, z))`)
     would need the K-1 code.
   - **Verdict:** safe; do it.
3. **Value chunking in the Triton attention** (`code/circatt_triton.py`; `defaults/defaults.tex`, the
   CUDA section). Past 32 value channels their tiled kernels spilled registers. Splitting the values into
   chunks of <= 32 channels that reuse the same scores took one layer from 75 to 5.4 ms (forward +
   backward) at 64-84 value channels.
   - **Ours:** `models/circulant_triton.py` holds one block of up to 128 channels; LGGS runs `Mh = 64`.
   - **Verdict:** benchmark before adopting; the kernels differ.
4. **CUDA graphs of the whole training step** (`code/graphstep.py`): 1.07-2x on launch-bound steps.
   - **Catch:** needs static shapes, and our knee widths vary (pad or bucket first).
   - **Verdict:** later.
5. **Already ours:** a compiled nonlinearity (our `compile_glue`), the guides fused into one attention
   pass (`joint_fused`), and the closed-form 1x1 self window (`PointwiseAdjacency`).

## Timings against ours, and what was ported (2026-12-04)

Training runs on **L40S** (torch's `--constraint=l40s`). Numbers below are from bigpurple's gl40s
nodes. Our harness is `scripts/bench_vs_dualcdl.py`. The real training loop is timed with
`PROFILE_STEPS=300` (training/step_profile.py). Knee: 640 x 368, 15 coils, R 8, batch 1.
The bigpurple jobs are 30551024, 30551618, 30551645, 30552125, 30552360 and 30552746.

**Node noise.** gl40s-8002 ran 1.5-4x slower than gl40s-8003 on identical code (a contended node).
Every before/after pair below is from one node (8003).

### Real L40S training step (median ms per step, the whole loop)

| cell | before | after | where the time went |
|---|---|---|---|
| LPDSNet | 226 | **157 (1.44x)** | online ESPIRiT 115 -> 43 |
| lggs_dualcdl | 453 | **273 (1.66x)** | ESPIRiT 111 -> 43; backward 247 -> 153 (the anchor in the clip kernel); forward 83 -> 66 |
| guide_split_ms32_dualcdl | 535 | **454 (1.18x)** | ESPIRiT 113 -> 43 only (see below) |

Before the ports, **online ESPIRiT was 51% of the LPDSNet step and 21-25% of the guided ones**: about
113 ms per slice, recomputed on the GPU every step.

### Ported

1. **Online ESPIRiT, DualCDL's route** (physics/smaps.py `espirit(method="fast", subspace="gram")`;
   tests/test_espirit_fast.py).
   - G comes from the kernels' cross-correlations on (2 ks - 1)^2 lags and two small DFT matrices.
     This replaces the C x n full-grid FFTs; the result is the same G to 1e-12.
   - The top eigenpair comes from 12 repeated squarings, with TF32 off around them. This replaces
     cuSOLVER's batched eigh (235 ms of GPU on the slow node).
   - The calibration subspace comes from the float64 eigendecomposition of A^H A on the CPU. This
     replaces the GPU SVD (52 ms).
   - Speed: 93 -> 36 ms per slice in isolation, and memory 3.4 -> 1.5 GB.
   - Accuracy, against a float64 reference: max 1.4e-3 and mean 4.5e-5 inside the object, the same
     as the float32 eigh path (1.3e-3).
   - 8 squarings lose the background, so it keeps 12.
   - `ESPIRIT_SPEED` in scripts/make_guided_recon_configs.py puts it in every newly generated config,
     and it is `online_smaps`'s default too, so a run resumed from a config saved before (no
     espirit_method key) gets it as well. `espirit_method="eigdecomp", espirit_subspace="svd"`
     reproduces the old maps exactly.
   - p95 is still about 95 ms; the CPU eigh probably competes with the loader's workers.
     DualCDL moves calibration into the DataLoader workers; we have not.
2. **The anchor inside the fused planar clip** (models/clip_triton.py `_scale_kernel_planar` /
   `_scale_backward_planar`, HAS_ANCHOR).
   - The ablation showed the anchor's max(xi, c |z|) cost lggs_dualcdl 35% of its step: four extra
     passes over the 169-channel code per layer, both ways.
   - The kernel reads z anyway, so the anchor is now formed in registers.
   - Its backward sends the envelope's gradient radially to z where the anchor binds.
   - The kernels pass their self-check against the eager formula on the GPU (tests on the CPU:
     tests/test_lggs_dualcdl.py `test_anchor_inside_the_fused_clip`).
   - Bench step: 327 -> 212 ms; peak memory 12.8 -> 9.9 GB.
   - GuideSplit gets it too, but gains little: it does run planar (the "planar state: requested
     but NOT in use" log line was wrong; `planar_state_report` did not know GuideSplitNet, fixed),
     and its anchor sits on R(s), which works on the Ms = 32 latent, not on a 169-channel code.
     GuideSplit's own speedups are below.
3. **1-D SENSE Gram for line masks** (operators/fourier.py `FFT2D.sense_gram`;
   tests/test_fast_gram.py).
   - When |m|^2 is constant along the readout, the length-H FFTs cancel.
   - Forward + backward: 0.60 -> 0.52 ms; about 3% of the LPDSNet step.
   - The line axis is memoised on the mask tensor itself, because training rebuilds E every step
     around the cached mask. A per-instance memo cost a host sync per step, which added about 20 ms
     to lggs_dualcdl's forward until fixed.

### GuideSplit's own speedups (2026-12-04)

GuideSplit is ~1.9x lggs_dualcdl per step (bench 405 vs 212 ms; 29.8 vs 9.9 GB). The work per layer is
not the issue -- both are memory-bound on the 169-channel code (320 x 184, ~80 MB planar) -- but
GuideSplit makes about twice the passes over it: two full-width duals (z_t, z_g) where LGGS has one,
the four 1x1 maps between the latent and the codes with their gate products, A_g g per layer (untied),
R(s) on top of the two clips, and more gradient accumulation (z_t has three consumers). Per layer,
forward + backward (`scripts/bench_vs_dualcdl.py --parts gslayer`, L40S gl40s-8003): dual t 2.9 ms,
latent step 2.9, dual g 2.3, R(s) 3.5 (launch-bound: 265 kernels, 1.4 ms of GPU), primal 1.8,
A_g g 1.0; the layer 14.2.

Two exact identities, one gate head (models/guide_split.py `GuideSplitLayer.COMMUTE_GATE`,
`FUSED_DUAL`; tests/test_guide_split.py `test_speed_paths_are_the_same_map`):

- K^H z = Wh(a z) = a Wh(z): the gate on the Ms-channel side. Latent step 2.9 -> 2.0 ms.
- K s = a W(h s) = W(a h s), and the dual's argument z + A x + W(-a h s) as one 3-way sum before the
  triton clip: no M-channel a (.) grad, the gate's gradient reduced over Ms channels. Duals
  2.9 / 2.3 -> 2.8 / 2.2 ms.

Bench step (job 30553862, two passes each): GPU busy 365 -> 337 (commute) -> **323 ms**; wall 406 ->
**371-386 ms**; peak **29.8 -> 22.3 GB**. The wall gains less than the GPU: the step is now ~85% busy,
the rest host-side launches (14k kernels a step, half of them in R(s)).

Tried and dropped: the sum AND the clip in one compiled function. Inductor stored the sum and re-read
the M-channel tensors three times in the backward; each dual got slower (2.3 -> 2.8 ms) than with the
hand-written clip.

### Not ported, and why

- **CUDA graphs** (`graphstep.py`): on the good node our steps keep the GPU 83-97% busy. MGLPDSNet
  also makes 88 host syncs per step and LGGS 30, which capture forbids. The ceiling is a few percent.
- **Fused guides, value chunking, polyfused kernels**: these are irrelevant at G 1. Our attention
  kernels already beat theirs, and polyfused loses to cuDNN.
- **Calibration in the DataLoader workers** (needs the noise and mask drawn in the worker): the next
  ESPIRiT step if the remaining 43 ms matters.

### Why "the whole guided attention call" lost

DualCDL's 0.8 / 2.0 ms (fused) and 2.1 / 2.9 ms (replicated / per guide) time **only the attention**,
on q, k, c, v handed in (their code/bench_lggs.py `guided_inputs`). Our 6.8 ms (A100) and 13.6 ms
(L40S, slow node) timed the **whole guided prox call**, which also includes:

- the 1x1 projections W_theta / W_phi / W_alpha of z and of every guide;
- the group norm;
- the beta map and the clip.

That is about 400 kernels, against about 110 for the attention alone. At a 128^2 latent those
launches, not the math, set the wall time: on the slow node the GPU was busy 3.9 of 12.0 ms.

Like for like (`--parts attn_only`, L40S, forward + backward):

| | ours | DualCDL (A100) |
|---|---|---|
| replicated query | **1.39 ms** | 2.1 ms |
| one call per guide | **1.96 ms** | 2.9 ms |

Our kernels are not behind. In a real knee step the attention is about 25-30% of LGGS's GPU time;
the convs dominate.

### Other things the benches turned up

- **Untuned cuDNN overstated our step times by 1.5-2.2x.** train.py autotunes
  (`training.cudnn_benchmark`), so the benches now do too (bench_guide_split.py included). The older
  bench_guide_split numbers (lggs 0.455 s, guide_split 0.558 s) were untuned.
- **LPDSNet at DualCDL's size** (K 30, M 19): ours takes 0.081 s per step on an A100, against their
  0.158 s with every option on.
- **TF32:** cuDNN runs our convs in TF32, while DualCDL keeps strict fp32. Turning TF32 off costs us
  2-8%.

## Design differences worth an A/B

| | DualCDL | ours | note |
|---|---|---|---|
| **guide bias** (`group.py` `guide_bias`) | a learned log-prior per layer on the guide logits in the joint softmax | none (`guide_blend="additive"` is a gain, not a logit offset) | A direct fix for the `randn` init starting with almost no guide attention: start it positive. |
| **similarity source** (`models.py` `group_sim_src`) | option to take q / k from the estimate's code A x_bar (`"est"`) or from its magnitude (`"mag"`), so self keys are the same kind of code as the guide keys A w | from the prox input (the pre-activation) | Relevant for PD -> PDFS. Their 8x ablation ran 2026-12-02 (`code/mri/curves_simsrc.py`); results are outside git. |
| **complex projections** (`cproj`, `init="lggs"`) | complex-linear W_theta, W_phi, W_alpha, real W_beta; W_theta complex standard normal, W_phi = W_theta, W_alpha orthonormal | real 1x1s on Re / Im (`models/prox.py::PixelConv`) | Open fidelity question: `notes/lggs_paper_alignment.md` keeps real W's, though Table S1's parameter count fits complex ones. Cheap as an option. |
| **anchor** (`group.py` `anchor`) | xi~ = max(xi, 0.25 \|v\|): the group clip keeps \|z\| <= 4 tau, no measured cost | none | Stability, not accuracy. |
| **thresholds** (`models.py` `thr`, `init_mult`) | homogeneous t1 * sigma_hat, sigma_hat the MAD of A^H y or learned estimator fields; started at 4 noise floors (`init_mult 4`: woke DualCDL's dead early layers, +0.06-0.10 dB on natural images) | constant tau0 = 0.5 plus a polynomial in the given sigma, which is near zero at vlow noise | Their scale follows each slice's aliasing; ours is one number for every slice. |
| **temperature** (`group.py` `temp`, `sigma_ref`) | rho_k sigma^2 (scale-equivariant), fixed for LGGS; MRI-scale noise levels saturate the softmax unless sigma_ref is set | learned noise-adaptive scale | Low priority at our fixed noise level. |
| **guides** (`models.py` `_forward`; `mri/train_mc.py`) | complex mean removed; scaled by their own max magnitude | mean removed per guide | Minor. |

Left out: their natural-image recommendations (zero-mean analysis filters against the stride-2
checkerboard, damping rather than momentum), which are untested on MRI.
