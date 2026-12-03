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
   - **Verdict:** safe; do it.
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
