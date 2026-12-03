from .cdlnet import CDLNet
from .dt_cdlnet import DTCDLNet
from .lpdsnet import LPDSNet
from .difflpdsnet import DiffLPDSNet
from .unet import Unet
from .normunet import NormUnet
from .ipalmnet import IPALMNet
from .groupcdl import GroupCDL
from .cclnet import CCLNet, Unet2D
from .multigrid import MGCDLNet, VCycle
from .ml_cdlnet import MLCDLNet, MLSplitCDLNet, MLSweep, MLSplitSweep
from .ml_lpds import MLLPDSLayer, MLLPDSNet
from .wavelet_lpds import WaveletLPDSLayer, WaveletLPDSNet
from .cascade_lpds import CascadeLPDSLayer, CascadeLPDSNet
from .lpds import LPDSLayer, LPDSStack
from .mg_lpds import MGLPDSNet, PDVCycle
from .guided_lpds import GuidedLPDSLayer, GuidedLPDSNet, LGGSNet
from .guided_cdl import GuidedGroupCDL, GuidedLISTALayer, LGGCDLNet
from .guided_prox import GuidedFenchelProx, GuidedGroupThreshold
from .ladmm import AltSplitCDLNet
from .sb_cdlnet import SBCDLNet
from .sb_groupcdl import SBGroupCDL
from .sb_guided_groupcdl import SBGuidedGroupCDL
from .sb_multigrid import SBMGCDLNet
from .sb_unet import SBUnet
from .sb_unet_lggs import SBUnetLGGS
from .sb_recon_unet import SBReconUnet
from .sb_recon_cdl import SBReconCDL
from .tgvn import TGVN, BridgeTGVN
from .guided_lpds import BridgeLGGS
from .unsb_nets import PatchDiscriminator, PatchEncoder, FeatureTap, PatchNCE, build_critics
from .forward_ops import ForwardOp


def build_model(cfg):

    model_type = cfg["model"]["type"]

    params = cfg["model"]["params"]

    if model_type == "CDLNet":
        return CDLNet(**params)

    elif model_type == "DTCDLNet":
        return DTCDLNet(**params)

    elif model_type == "LPDSNet":
        return LPDSNet(**params)

    elif model_type == "DiffLPDSNet":
        return DiffLPDSNet(**params)
    
    elif model_type == 'Unet':
        return Unet(**params)

    elif model_type == 'NormUnet':
        return NormUnet(**params)

    elif model_type == "IPALMNet":
        return IPALMNet(**params)
    
    elif model_type == "GroupCDL":
        return GroupCDL(**params)
    elif model_type == "CCLNet":
        return CCLNet(**params)
    elif model_type == "Unet2D":
        return Unet2D(**params)

    # Schrodinger-bridge CDLNet: two-fidelity unrolled ISTA over a shared sparse code
    # (target-domain + prior-domain dictionaries). Its schedule params must match cfg["i2sb"].
    elif model_type == "SBCDLNet":
        return SBCDLNet(**params)

    # Same two-fidelity bridge scaffold as SBCDLNet, with GroupCDL's nonlocal group-sparsity
    # prox in place of the soft threshold. Its schedule params must match cfg["i2sb"] too.
    elif model_type == "SBGroupCDL":
        return SBGroupCDL(**params)

    # SBGroupCDL's bridge scaffold with LGGCDL's GUIDED group threshold: guides (same-session
    # contrasts, or a CT1 from another study) shape the adjacency only, never the intensities.
    # Real-valued ISTA form (an LPDS/LGGS bridge variant is also viable on real data). Schedule params
    # must match cfg["i2sb"], and the loader must actually deliver guides (train_i2sb checks).
    elif model_type in ("SBGuidedGroupCDL", "SBLGGCDL"):
        return SBGuidedGroupCDL(**params)

    # The same two-fidelity bridge scaffold, solved by multigrid V-cycles: the two fidelities
    # collapse into one CDL problem under a channel-gain operator (operators/gain.py), so the
    # V-cycle applies unchanged. Its schedule params must match cfg["i2sb"] too.
    elif model_type == "SBMGCDLNet":
        return SBMGCDLNet(**params)

    # The I2SB paper's regressor: ADM's UNet conditioned on the bridge STEP (not sigma) via a
    # sinusoidal embedding + per-ResBlock FiLM. Like the SB* nets it inverts sigma through its
    # own schedule copy, so model.params must match cfg["i2sb"].
    elif model_type == "SBUnet":
        return SBUnet(**params)

    # SBUnet -> K LGGS sweeps on its CT1 estimate (E = Identity), the prior study's CT1 as the
    # guide. Train with training.u_weight > 0 so the UNet output stays a CT1 estimate.
    elif model_type == "SBUnetLGGS":
        return SBUnetLGGS(**params)

    # SBUnet as an I2SB RECONSTRUCTION regressor (task "i2sb_recon"): complex x_t (and the
    # zero-filled x1) in as planar channels, complex x0_hat out. Ignores y / E.
    elif model_type == "SBReconUnet":
        return SBReconUnet(**params)

    # SBCDLNet as an I2SB RECONSTRUCTION regressor: complex filters on [x_t, x1], x1 the prior
    # fidelity's input. Ignores y / E (image_domain_only). Schedule params match cfg["i2sb"].
    elif model_type == "SBReconCDL":
        return SBReconCDL(**params)

    # TGVN (models/tgvn/): the trust-guided variational network, vendored. `guided: false` is the
    # paper's matched image-domain E2E-VarNet (no side information).
    elif model_type == "TGVN":
        return TGVN(**params)

    # TGVN as an I2SB x0-regressor (task "i2sb_recon"): known maps, complex output, cascades
    # started at x_t, Phi conditioned on the bridge position. Schedule params match cfg["i2sb"].
    elif model_type == "BridgeTGVN":
        return BridgeTGVN(**params)
    elif model_type == "ContrastTransfer":
        # a tiny guide-contrast transfer (task "contrast_transfer"), pretrained, then frozen
        # inside LGGS via guide_transfer (models/contrast_transfer.py)
        from .contrast_transfer import ContrastTransfer
        return ContrastTransfer(**params)
    elif model_type == "AcsContrastTransfer":
        # the guide's contrast calibrated on the measurement's ACS (scripts/acs_transfer.py)
        from .contrast_transfer import AcsContrastTransfer
        return AcsContrastTransfer(**params)
    elif model_type in ("BridgeLGGS", "SBLGGS"):
        # LGGS as an i2sb_recon bridge regressor (models/guided_lpds.py::BridgeLGGS)
        if params.get("guide_window", 1) <= 1 or params.get("Mh") is None:
            raise ValueError(f"{model_type} needs guide_window > 1 and Mh, as LGGS does")
        return BridgeLGGS(**params)

    # Multi*level* family (models/ml_cdlnet.py): the hierarchy is the MODEL
    # (x = D_1 D_2 ... D_L g_L), not a solver device, so the transfer operators
    # are the learned strided dictionaries and E is applied at level 1 only.
    #   MLCDLNet      unrolled ML-ISTA: one state tensor, g_L, no skips
    #   MLSplitCDLNet unrolled linearized ADMM: one code + one dual per level,
    #                 which is where the skip connections come from
    # `MLGroupCDL` / `MLSplitGroupCDL` are the same classes with the nonlocal
    # group prox, gated the same way MGGroupCDL is.
    elif model_type in ("MLCDLNet", "MLGroupCDL",
                        "MLSplitCDLNet", "MLSplitGroupCDL"):
        params = dict(params)
        if "Group" in model_type:
            if params.get("W", 1) <= 1 or params.get("Mh") is None:
                raise ValueError(
                    f"{model_type} needs a group prox: set W > 1 (attention "
                    f"window side, odd) and Mh (attention channels). "
                    f"Got W={params.get('W', 1)}, Mh={params.get('Mh')}.")
        cls = MLSplitCDLNet if "Split" in model_type else MLCDLNet
        return cls(**params)

    # Multilevel LPDS (models/ml_lpds.py): the ANALYSIS-form multilevel prior
    # sum_l lambda_l ||A_l ... A_1 x||_1, solved by unrolled Condat-Vu. One dual
    # per level, all updated in parallel from the same x (no sweep ordering),
    # and the primal IS the image (no read-out dictionary). L=1 is exactly
    # MGLPDSNet with an int K. `MLGroupLPDS` is the same class with the
    # nonlocal group prox at every level, gated the way MGGroupLPDS is.
    elif model_type in ("MLLPDSNet", "MLGroupLPDS"):
        params = dict(params)
        if model_type == "MLGroupLPDS":
            if params.get("window", 1) <= 1 or params.get("Mh") is None:
                raise ValueError(
                    f"MLGroupLPDS needs a group prox: set window > 1 "
                    f"(attention window side, odd) and Mh (attention "
                    f"channels). Got window={params.get('window', 1)}, "
                    f"Mh={params.get('Mh')}. For the plain soft-threshold "
                    f"prox use MLLPDSNet.")
        elif params.get("window", 1) > 1:
            raise ValueError(
                "MLLPDSNet was given window > 1, which builds a GROUP prox. "
                "Use MLGroupLPDS so the config states that intent.")
        return MLLPDSNet(**params)

    # LPDSNet with a DT-CWT-initialised analysis cascade (models/wavelet_lpds.py):
    # grouped by tree, every band carried to depth 3, one dual on the deepest code.
    elif model_type == "WaveletLPDSNet":
        return WaveletLPDSNet(**params)

    # The same one-dual cascade with the wavelet structure removed
    # (models/cascade_lpds.py): dense random convs 16/64/256, each level
    # spectrally normalised on its own.
    elif model_type == "CascadeLPDSNet":
        return CascadeLPDSNet(**params)

    # Multigrid family, all one class:
    #   K = [K_outer, [iters_per_level...]]  -> V-cycle iterations
    #   K = int                              -> ordinary CDLNet, same blocks
    #   Mh + W > 1                           -> group (nonlocal) prox
    #   dual=True                            -> LPDS: z <- u - prox(u)
    # The four names differ only in the flags they pin, and exist so that a
    # config states its intent (and fails loudly if it contradicts it).
    elif model_type in ("MGCDLNet", "MGGroupCDL"):
        params = dict(params)
        if params.get("dual"):
            raise ValueError(
                f"{model_type} was given dual=true. `dual` on a CDLNet is the "
                f"LISTA-layer imitation of LPDS -- a Fenchel prox and a "
                f"`y~ - D z` read-out, with ONE variable and no tau/theta "
                f"extrapolation. Use MGLPDS (or MGGroupLPDS for the nonlocal "
                f"prox), which build the real primal-dual net.")
        if model_type == "MGGroupCDL":
            if params.get("W", 1) <= 1 or params.get("Mh") is None:
                raise ValueError(
                    f"{model_type} needs a group prox: set W > 1 (attention "
                    f"window side, odd) and Mh (attention channels). "
                    f"Got W={params.get('W', 1)}, Mh={params.get('Mh')}.")
        return MGCDLNet(**params)

    # Multigrid Learned Primal-Dual Splitting -- the port of mg_lpds.jl.
    # Propagates a primal-dual PAIR with over-relaxation and a two-field FAS
    # correction. `K` follows the MGCDLNet convention, so K as a plain int
    # gives an ordinary LPDS stack from the same blocks and the multigrid
    # ablation is one key.
    elif model_type in ("MGLPDSNet", "MGLPDS", "MGGroupLPDS"):
        # The REAL primal-dual nets: an (x, z) pair, tau/theta extrapolation
        # and two FAS corrections. `MGGroupLPDS` differs only in what sits
        # in the prox slot -- a GroupThreshold instead of a SoftThreshold --
        # so nonlocal self-similarity is applied at EVERY grid level rather
        # than once at full resolution.
        #
        # ALL THREE NAMES BUILD THE REAL NET. There is deliberately no way
        # to ask for the old MGCDLNet(dual=True) imitation any more: it
        # shares a name family with LPDS but is a different algorithm.
        params = dict(params)
        # MGGroupLPDS USED to mean MGCDLNet(dual=True, W>1, Mh) -- a LISTA
        # layer with a Fenchel prox, no primal variable, no extrapolation. It
        # now means the real primal-dual net. The two take different keys, so
        # catch an old config by name rather than letting it fail on an
        # unexpected kwarg deep in a constructor.
        # `MGLPDS` / `MGGroupLPDS` used to build MGCDLNet(dual=True): a LISTA
        # layer with a Fenchel prox, ONE variable, no tau/theta. That reading
        # is gone -- dual now always means the real thing -- so translate the
        # one key that carries over and refuse the ones that do not.
        if "W" in params and "window" not in params:
            params["window"] = params.pop("W")
        params.pop("dual", None)              # implied by the name; not a kwarg
        orphans = [k for k in ("eta0", "eta_degrees") if k in params]
        if orphans:
            raise ValueError(
                f"{model_type} does not take {orphans}: `eta` scales the FAS "
                f"correction in a LISTA layer, and the primal-dual sweep "
                f"subtracts pi_x / pi_z unscaled. Drop them. (These keys mean "
                f"the config was written for the old MGCDLNet(dual=True) "
                f"reading of this name.)")
        if model_type == "MGGroupLPDS":
            if params.get("window", 1) <= 1 or params.get("Mh") is None:
                raise ValueError(
                    f"MGGroupLPDS needs a group prox: set window > 1 "
                    f"(attention window side, odd) and Mh (attention "
                    f"channels). Got window={params.get('window', 1)}, "
                    f"Mh={params.get('Mh')}. For the plain soft-threshold "
                    f"prox use MGLPDSNet.")
        elif params.get("window", 1) > 1:
            raise ValueError(
                "MGLPDSNet was given window > 1, which builds a GROUP prox. "
                "Use MGGroupLPDS so the config states that intent.")
        return MGLPDSNet(**params)

    # LGGS -- Longitudinally-Guided Group-Sparse reconstruction: the LPDS unrolling
    # whose dual prox is a GUIDED group threshold, so a fully-sampled prior study
    # shapes the nonlocal grouping without contributing its own intensities.
    # `window` is the SELF window and is 1 in every published LGGS config (the
    # guide window carries the nonlocality), so unlike MGGroupLPDS it is not an
    # error here.
    # JOINT LGGS (models/joint_lggs.py): the target and an equally accelerated guide reconstructed
    # together, per-contrast convs, one group threshold on both images' codes after K0
    # independent-LPDS warm-up layers. Takes the side k-space as its guide.
    elif model_type in ("JointLGGS", "JointLGGSNet"):
        from .joint_lggs import JointLGGSNet
        return JointLGGSNet(**params)

    # NCSR-LPDS (models/ncsr_lpds.py, prototype): LPDS whose prior centres each code on a
    # complex (phase-transported) attention average of its own neighbours and the guide's codes,
    # ||(I - beta Gamma_zz) A x - beta Gamma_zw A_g w||_1 -- values shared, not energies.
    elif model_type in ("NCSRLPDS", "NCSRLPDSNet"):
        from .ncsr_lpds import NCSRLPDSNet
        return NCSRLPDSNet(**params)

    elif model_type in ("GuideSplit", "GuideSplitNet"):
        # a shared latent with sparse contrast-specific residuals (notes/guide_split_objective.md)
        from .guide_split import GuideSplitNet
        return GuideSplitNet(**params)

    elif model_type in ("LGGS", "GuidedLPDSNet", "LGGSNet"):
        params = dict(params)
        if params.get("guide_window", 1) <= 1:
            raise ValueError(
                f"{model_type} needs guide_window > 1 (odd): with a 1x1 guide "
                f"window each guide adjacency has a single neighbour and the "
                f"guide contributes only its co-located pixel, which is not a "
                f"nonlocal guide at all. The published setting is "
                f"guide_window=15.")
        if params.get("Mh") is None:
            raise ValueError(
                f"{model_type} needs Mh (the compressed attention channel "
                f"count): the guided prox builds its similarity from "
                f"W_theta/W_phi, which only exist when Mh is set.")
        return LGGSNet(**params)

    # LGGS's ISTA sibling: the same guided group threshold, applied as SHRINKAGE
    # rather than through its Fenchel conjugate (clipping). Clipping has zero
    # radial derivative for |z| > tau, but that does NOT stop a real-valued LGGS
    # from learning -- measured: no parameter family is dead in real-weight LGGS
    # that is alive in complex-weight LGGS. Both LGGS and LGGCDL are valid on real
    # data; see models/guided_cdl.py.
    elif model_type in ("GuidedGroupCDL", "LGGCDL", "LGGCDLNet"):
        params = dict(params)
        if params.get("guide_window", 1) <= 1:
            raise ValueError(
                f"{model_type} needs guide_window > 1 (odd): with a 1x1 guide "
                f"window each guide adjacency has a single neighbour and the "
                f"guide contributes only its co-located pixel, which is not a "
                f"nonlocal guide at all. The published setting is "
                f"guide_window=15.")
        if params.get("Mh") is None:
            raise ValueError(
                f"{model_type} needs Mh (the compressed attention channel "
                f"count): the guided prox builds its similarity from "
                f"W_theta/W_phi, which only exist when Mh is set.")
        if params.get("is_complex"):
            raise ValueError(
                f"{model_type} does not support is_complex=true. For a complex "
                f"guided net use LGGS (model type 'LGGS'), whose primal-dual "
                f"iteration is built for complex data.")
        return GuidedGroupCDL(**params)

    # unrolled linearized ADMM with a learned CDL prox (+ optional joint coils)
    elif model_type == "E2EVarNet":
        # fastMRI's End-to-End VarNet, vendored unmodified under
        # models/e2evarnet/_fastmri/. It estimates its OWN coil maps (that is
        # the method) and returns an RSS MAGNITUDE image, so it is comparable
        # on the magnitude metrics this grid reports and on nothing else.
        from .e2evarnet import E2EVarNet
        return E2EVarNet(**params)

    elif model_type == "RAM":
        # The Reconstruct Anything Model (github.com/matthieutrs/ram), vendored
        # under models/ram/_upstream/ with one import moved. Imported lazily:
        # it needs deepinv, which no other model here does.
        from .ram import RAM
        return RAM(**params)

    elif model_type == "AltSplitCDLNet":
        return AltSplitCDLNet(**params)

    # Learned data-consistency operator E(CT1[, T2, FLAIR]) -> T1 (models/forward_ops.py),
    # trained on its own by task "forward_op".
    elif model_type == "ForwardOp":
        return ForwardOp(**params)

    # Synthesis net G trained jointly with a backward map F through a cycle loss
    # (models/cycle.py; the loss term is training/synthesis.py's cycle_weight).
    elif model_type == "CycleSynth":
        from .cycle import CycleSynth
        return CycleSynth(**params)

    raise ValueError
