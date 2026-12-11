"""training/cuda_graphs.py: the switch, the generator's GuideSplit default, and (on a GPU) that a
replayed step is the eager step -- across shapes, with a re-capture, and with a clean eager
fallback when the closure syncs."""
import copy
import json
import os
import subprocess
import sys
import tempfile

import pytest
import torch
from torch import nn

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from training.cuda_graphs import StepGraphs, enabled  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")


def test_enabled_switch(monkeypatch):
    monkeypatch.delenv("IMMAP_CUDA_GRAPHS", raising=False)
    assert not enabled(None, "cpu") and not enabled(True, "cpu")        # never on a CPU
    assert not enabled(False, "cuda") and not enabled(None, "cuda")
    with pytest.raises(ValueError):
        enabled("yes", "cuda")
    monkeypatch.setenv("IMMAP_CUDA_GRAPHS", "0")
    assert not enabled(True, "cuda")                                    # the env var wins
    monkeypatch.setenv("IMMAP_CUDA_GRAPHS", "2")
    with pytest.raises(ValueError):
        enabled(True, "cuda")
    if torch.cuda.is_available():
        monkeypatch.setenv("IMMAP_CUDA_GRAPHS", "1")
        assert enabled(False, "cuda") and enabled(None, "cuda")


def test_generator_turns_graphs_on_for_guide_split_only():
    with tempfile.TemporaryDirectory() as out:
        subprocess.run([sys.executable, "scripts/make_guided_recon_configs.py", "--out", out,
                        "--support-mask", "--accels", "8", "--guide-accels", "1", "--models",
                        "guide_split_ms32_dualcdl", "tgvn_c6_ownmaps"],
                       check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        d = os.path.join(out, "knee", "guided")
        gs = json.load(open(os.path.join(d, "guide_split_ms32_dualcdl_R8_g1.json")))
        tg = json.load(open(os.path.join(d, "tgvn_c6_ownmaps_R8_g1.json")))
    assert gs["training"].get("cuda_graphs") is True
    assert gs["training"].get("planar_state") is True               # LGGS's speed flags kept
    assert "cuda_graphs" not in tg["training"]


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(2, 8, 3, padding=1)
        self.b = nn.Conv2d(8, 2, 3, padding=1)
        self.unused = nn.Linear(3, 3)                                # never gets a gradient

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


def _loss(net):
    def fn(t):
        out = net(t["x"])
        return {"loss": ((out - t["y"]) ** 2).mean(), "out": out}
    return fn


def _eager(net, t, clip):
    for p in net.parameters():
        p.grad = None
    loss = _loss(net)(t)["loss"]
    loss.backward()
    gn = nn.utils.clip_grad_norm_(net.parameters(), clip)
    return loss.detach(), gn, {n: (None if p.grad is None else p.grad.clone())
                               for n, p in net.named_parameters()}


def _batch(h, w, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return {"x": torch.randn(1, 2, h, w, device="cuda", generator=g),
            "y": torch.randn(1, 2, h, w, device="cuda", generator=g)}


@cuda
def test_replay_matches_eager_across_shapes():
    torch.manual_seed(0)
    net = _Tiny().cuda()
    ref = copy.deepcopy(net)                      # the eager twin: its own .grad, same weights
    G = StepGraphs(net, clip_grad=0.05, verbose=False)
    for i, (h, w) in enumerate([(32, 24), (32, 24), (32, 28), (32, 24), (32, 28)]):
        t = _batch(h, w, i)
        ref.load_state_dict(net.state_dict())
        le, gne, ge = _eager(ref, t, 0.05)
        out = G((h, w), t, _loss(net))
        assert out is not None
        torch.testing.assert_close(out["loss"], le, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(out["grad_norm"], gne, rtol=1e-5, atol=1e-6)
        for n, p in net.named_parameters():
            if ge[n] is None:
                assert p.grad is None, n          # an unused parameter keeps no gradient
            else:
                torch.testing.assert_close(p.grad, ge[n], rtol=1e-5, atol=1e-6)
        with torch.no_grad():                     # the weights move in place, as Adam does
            for p in net.parameters():
                if p.grad is not None:
                    p.sub_(0.1 * p.grad)
    assert len(G.graphs) == 2 and not G.failed
    assert G.n_captures == 3                      # (32, 24); then both again after (32, 28)


@cuda
def test_a_syncing_closure_falls_back_to_eager():
    net = _Tiny().cuda()
    G = StepGraphs(net, verbose=False)

    def fn(t):
        loss = ((net(t["x"]) - t["y"]) ** 2).mean()
        if loss.item() > -1:                      # a host sync: not capturable
            pass
        return {"loss": loss}

    with pytest.warns(UserWarning, match="capture failed"):
        assert G((32, 24), _batch(32, 24, 0), fn) is None
    assert G.failed and G((32, 24), _batch(32, 24, 1), fn) is None
    assert all(p.grad is None for p in net.parameters())   # handed back clean to the eager path


@cuda
def test_too_many_shapes_frees_the_graphs():
    """Past max_shapes the graphs and their pool are dropped and the run goes eager -- not kept
    alive beside an eager step (the knee's 9th width beside 8 graphs: out of memory, 2026-12-11)."""
    net = _Tiny().cuda()
    G = StepGraphs(net, max_shapes=2, verbose=False)
    for hw in ((32, 24), (32, 28)):
        assert G(hw, _batch(*hw, 0), _loss(net)) is not None
    with pytest.warns(UserWarning, match="more than 2 input shapes"):
        assert G((32, 20), _batch(32, 20, 0), _loss(net)) is None
    assert G.failed and not G.graphs and G.pool is None
    assert G((32, 24), _batch(32, 24, 1), _loss(net)) is None      # eager from here on
    assert all(p.grad is None for p in net.parameters())
