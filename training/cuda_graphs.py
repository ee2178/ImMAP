"""
CUDA graphs for a training step: forward + loss + backward + gradient clip replayed from one
captured graph per input shape (`training.cuda_graphs`, off by default).

Why
---
The unrolled guided nets are launch-bound, not compute-bound: the joint GuideSplit step launches
~22k kernels, and the GPU sat idle for half of every step while the host issued them (A100 and
L40S, 2026-12-09, .claude_bench/bench_gs_gpu.py). A graph replays the whole step's kernels with
one launch. Measured on the g4 joint cell (guide_split_joint_sym_glogit_gacs, gate_dK 5), network
step without the measurement: L40S 0.753 -> 0.433 s (1.74x), A100 0.805 -> 0.427 s (1.89x), losses
equal and gradients as close to eager as eager is to itself (.claude_bench/gs_graph.py).

What is captured, and what is not
---------------------------------
Captured: `fn(inputs)` -- the caller's closure that builds the operators from the input tensors,
runs the net and returns the loss (and whatever else it wants back) -- then `loss.backward()` and
`clip_grad_norm_`. Not captured: the measurement (masks, noise, online coil maps: random, and the
map estimate syncs), the finite check, `opt.step()`, `net.project()`, the scheduler, validation.
The optimizer and the projection write the parameters IN PLACE, which is what a graph reads on its
next replay, so nothing has to be re-captured when the weights move.

The contract the closure must keep
----------------------------------
* No host sync (`.item()`, `bool(tensor)`, `.tolist()`, data-dependent Python control flow) in
  `fn`, the net's forward or its backward. The first capture that meets one fails; the step then
  runs eagerly, and so does every later one, with one warning (as compile_glue falls back).
* Inputs: a dict of tensors. Everything that changes the computation's STRUCTURE (shapes, the
  embedding size, a Python flag) goes in `key`: one graph per key.
* Caches keyed on a tensor's identity (operators/fourier.py memoises a mask's line axis on the mask
  tensor) are met with the SAME static tensors at warm-up and at capture, so the capture finds
  them filled and never syncs.

Memory: one graph's private pool holds a step's activations (~25 GB for the joint GuideSplit
cell), and ALL graphs share that one pool. An eager pass beside a live pool would need a second
copy, so a new shape drops every graph, warms the new shape up eagerly with no pool alive, and
re-captures every shape seen so far, largest first so the smaller captures reuse its freed blocks
(a few seconds each; the fastMRI knee train set has at least 5 widths, 322-372). If a capture
fails (a host sync, or out of memory), every graph and the pool are freed and training goes on
eagerly.
"""

from __future__ import annotations

import gc
import os
import time
import warnings

import torch
from torch import nn


def enabled(flag, device):
    """A config's `training.cuda_graphs` (true / false / absent) -> on? IMMAP_CUDA_GRAPHS=1|0 wins
    when set (a run switched either way without editing its saved config, as IMMAP_PLANAR_STATE).
    Off on a non-CUDA device."""
    env = os.environ.get("IMMAP_CUDA_GRAPHS", "").strip().lower()
    if env:
        if env not in ("0", "1", "true", "false", "on", "off"):
            raise ValueError(f"IMMAP_CUDA_GRAPHS must be 0 or 1, got {env!r}")
        flag = env in ("1", "true", "on")
    if flag is not None and not isinstance(flag, bool):
        raise ValueError(f"training.cuda_graphs must be true or false, got {flag!r}")
    return bool(flag) and torch.device(device).type == "cuda" and torch.cuda.is_available()


class StepGraphs:
    # max_shapes (2026-12-11): 16, was 8. The knee train set has 9 widths (320-400); the 9th ran
    # EAGERLY beside the 8 live graphs, so its step needed the eager activations on top of the
    # graph pool -- 23.3 GB + ~23 GB on a 44 GB L40S, out of memory at step 296 (Ms 32 GuideSplit).
    # Extra shapes are cheap in the shared pool (8 shapes: 21.0 -> 23.3 GB). Past the limit the
    # graphs are now dropped and the run goes eager, rather than keeping the pool alive beside an
    # eager step it may not leave room for.
    def __init__(self, net, clip_grad=None, warmup=3, max_shapes=16, verbose=True):
        self.net = net
        self.clip = float("inf") if clip_grad is None else float(clip_grad)
        self.warmup = int(warmup)
        self.max_shapes = int(max_shapes)
        self.verbose = verbose
        self.static = {}            # key -> dict of input tensors the graph reads
        self.graphs = {}            # key -> (CUDAGraph, outputs dict)
        self.pool = None
        self.failed = False         # a capture failed: eager for the rest of the process
        self.eager_keys = set()     # shapes past max_shapes: eager
        self.used = None            # the parameters that receive a gradient (from the warm-up)
        self.n_captures = 0
        self.t_capture = 0.0
        self._fns = {}              # key -> the closure it was captured with
        override = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        if override is not None:
            # AccumulateGrad nodes made by eager passes on the default stream would otherwise
            # pull it into the capture (torch >= 2.13 refuses the capture instead)
            override(True)

    # -- public -----------------------------------------------------------------------------------
    def active(self, key):
        return not self.failed and key not in self.eager_keys

    def __call__(self, key, inputs, fn):
        """Replay the graph for `key` on `inputs` -> fn's output dict (static tensors, overwritten
        by the next replay of the same shape) plus "grad_norm" (before clipping). The parameters'
        .grad hold this step's clipped gradients. Returns None when this step must run eagerly
        (capture failed now or earlier, or too many shapes): the caller then runs its eager path."""
        if not self.active(key):
            return None
        if key not in self.graphs:
            if len(self.static) >= self.max_shapes:
                self._give_up(f"more than {self.max_shapes} input shapes ({key}); the graphs are "
                              f"freed so the eager steps have the memory")
                return None
            msg = None
            try:
                self._add_shape(key, inputs, fn)
            except Exception as err:                      # noqa: BLE001 -- any refusal
                # only the message leaves the except block: the exception's traceback holds the
                # failed capture's frames (its graph, pool and activations), which would keep
                # the memory the eager fallback needs (seen: an eager OOM right after the give-up)
                msg = f"{type(err).__name__}: {str(err).splitlines()[0] if str(err) else ''}"
            if msg is not None:
                self._give_up(msg)
                return None
        g, out = self.graphs[key]
        st = self.static[key]
        for k, v in inputs.items():
            st[k].copy_(v, non_blocking=True)
        g.replay()
        return out

    # -- internals --------------------------------------------------------------------------------
    def _params(self):
        return [p for p in self.net.parameters() if p.requires_grad]

    def _zero(self):
        grads = [p.grad for p in self.used]
        if grads:
            torch._foreach_zero_(grads)

    def _clip(self):
        return nn.utils.clip_grad_norm_(self.used, self.clip, foreach=True)

    def _drop_graphs(self):
        self.graphs.clear()
        self.pool = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def _add_shape(self, key, inputs, fn):
        t0 = time.time()
        self._drop_graphs()                               # no pool alive during the warm-up
        st = {k: v.detach().clone() for k, v in inputs.items()}
        self.static[key], self._fns[key] = st, fn
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            if self.used is None:
                # which parameters get a gradient at all: those keep a persistent .grad the graph
                # accumulates into; the rest stay None, so the optimizer never sees a zero
                # gradient (or weight decay) it would not have seen eagerly
                for p in self._params():
                    p.grad = None
                fn(st)["loss"].backward()
                self.used = [p for p in self._params() if p.grad is not None]
            for _ in range(self.warmup):
                self._zero()
                fn(st)["loss"].backward()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        # every shape seen so far, one pool, LARGEST FIRST: a later (smaller) capture then reuses
        # the blocks the larger one freed. Smallest first, each larger shape found no freed block
        # big enough and grew the pool by most of a step (L40S, g1 cell: 18.6 GB for one shape,
        # 31.1 GB for two; out of memory at the third)
        for k in sorted(self.static, key=lambda k: -sum(v.numel() for v in
                                                         self.static[k].values())):
            self._capture(k)
        self.t_capture += time.time() - t0
        if self.verbose:
            mem = torch.cuda.memory_reserved() / 2 ** 30
            print(f"[cuda_graphs] shape {key}: {len(self.graphs)} graph(s) captured "
                  f"({time.time() - t0:.1f} s; {mem:.1f} GB reserved)", flush=True)

    def _capture(self, key):
        st, fn = self.static[key], self._fns[key]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self._zero()
            out = fn(st)
            out["loss"].backward()
            gn = self._clip()
            out = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in out.items()}
            out["grad_norm"] = gn
        if self.pool is None:
            self.pool = g.pool()
        self.graphs[key] = (g, out)
        self.n_captures += 1

    def _give_up(self, msg):
        self.failed = True
        self.static.clear()
        self._fns.clear()
        try:
            self._drop_graphs()
        except Exception:                                 # noqa: BLE001
            pass
        for p in self._params():
            p.grad = None
        if self.verbose:
            print(f"[cuda_graphs] gave up; {torch.cuda.memory_reserved() / 2 ** 30:.1f} GB "
                  f"reserved after freeing", flush=True)
        warnings.warn(f"cuda_graphs: capture failed ({msg}); training continues eagerly -- same "
                      f"steps, without the speed-up")
