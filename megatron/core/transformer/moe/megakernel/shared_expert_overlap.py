# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Overlap the shared expert on a side stream with the TE MoE op's communication.

Across nodes the MoE op's combine and dX combine outlast its GEMMs, and the shared expert depends
on none of them, so it runs on a side stream beside them:

TE_MOE_SE_OVERLAP (forward, also the recomputed forward):
  serial    (default) before the router, on the current stream, as upstream does;
  combine   on the side stream once the MoE op's dispatch + FC1 completes: beside FC2 and the
            combine. (Earlier start/dispatch modes were removed: no overlap benefit and unsafe
            with DDP overlap_param_gather.)
TE_MOE_SE_BWD (backward; valid only when TE_MOE_SE_OVERLAP=combine):
  auto      as soon as its gradient exists (autograd's own stream synchronization);
  dgrad     once the MoE op's FC1 data gradient completes: beside the dX combine.
TE_MOE_SE_PRIORITY: the side stream's priority (0: the default; negative: higher).
"""

import os

import torch

FWD_MODE = os.environ.get("TE_MOE_SE_OVERLAP", "serial")
BWD_MODE = os.environ.get("TE_MOE_SE_BWD", "auto")
_PRIORITY = int(os.environ.get("TE_MOE_SE_PRIORITY", "0"))
if FWD_MODE not in ("serial", "combine"):
    raise ValueError(
        f"TE_MOE_SE_OVERLAP={FWD_MODE!r}: supported modes are 'serial' or 'combine' "
        "(start/dispatch were removed due to no overlap gain and overlap_param_gather races)"
    )
if BWD_MODE not in ("auto", "dgrad"):
    raise ValueError(f"TE_MOE_SE_BWD={BWD_MODE!r}: supported modes are 'auto' or 'dgrad'")
if FWD_MODE == "serial" and BWD_MODE != "auto":
    raise ValueError(
        f"TE_MOE_SE_BWD={BWD_MODE!r} requires TE_MOE_SE_OVERLAP='combine' "
        "(would otherwise be silently ignored)"
    )

_side_stream = None
missed_gates = 0  # backward gates that found no stage event (an ordering failure)


def side_stream() -> torch.cuda.Stream:
    """The shared expert's side stream (one per process)."""
    global _side_stream
    if _side_stream is None:
        _side_stream = torch.cuda.Stream(priority=_PRIORITY)
    return _side_stream


def set_te_stage_hook(hook):
    """transformer_engine's moe_overlap.set_stage_hook (requires TE moe_overlap.set_stage_hook);
    returns the previous hook. Without it only the hook-free modes work."""
    try:
        from transformer_engine.pytorch.ops.fused import moe_overlap
    except ImportError:
        moe_overlap = None
    setter = getattr(moe_overlap, "set_stage_hook", None)
    if setter is None:
        if hook is not None and (FWD_MODE == "combine" or BWD_MODE != "auto"):
            raise RuntimeError(
                f"TE_MOE_SE_OVERLAP={FWD_MODE} / TE_MOE_SE_BWD={BWD_MODE} need a TE whose "
                "moe_overlap has set_stage_hook"
            )
        return None
    return setter(hook)


class StageEvents:
    """One MoE call's events at the TE op's stages, recorded by the op's stage hook."""

    def __init__(self):
        self.fwd = None  # forward: dispatch + FC1 done (combine mode)
        self.bwd = None  # backward: the TE_MOE_SE_BWD stage

    @staticmethod
    def _recorded():
        event = torch.cuda.Event()
        event.record()
        return event

    def hook(self, stage):
        """transformer_engine moe_overlap stage hook."""
        if stage == "fwd_dispatch_done" and FWD_MODE == "combine":
            self.fwd = self._recorded()
        elif stage == "bwd_dgrad_event" and BWD_MODE == "dgrad":
            # Recorded here only to create the CUDA event; the call records it again after FC1's
            # data-gradient GEMM.
            self.bwd = self._recorded()
            return self.bwd
        return None


class _BackwardGate(torch.autograd.Function):
    """Identity on the shared expert's output (on the side stream). In backward the side stream
    waits for the MoE op's chosen backward stage before the shared expert's backward."""

    @staticmethod
    def forward(ctx, x, events):
        ctx.events = events
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        if ctx.events.bwd is not None:
            torch.cuda.current_stream().wait_event(ctx.events.bwd)
        else:
            # Autograd ran the gate before the MoE op's backward reached the stage: no overlap
            # control (counted for the bench's report).
            global missed_gates
            missed_gates += 1
        return grad, None


def _fused_op_sequence_nr(moe_output):
    """Sequence number of the TE fused MoE op's autograd node: the first node below moe_output's
    grad_fn chain (views, reshapes) whose name names TE's op fuser; else the chain's smallest."""
    node, smallest = moe_output.grad_fn, None
    for _ in range(16):
        if node is None:
            break
        seq = node._sequence_nr()
        smallest = seq if smallest is None else min(smallest, seq)
        if "Fuser" in type(node).__name__:
            return seq
        nexts = [n for n, _ in node.next_functions if n is not None]
        node = nexts[0] if nexts else None
    return smallest


def gate_backward(shared_output, events, moe_output):
    """Gate the shared expert's backward behind the MoE op's backward stage (TE_MOE_SE_BWD other
    than auto). The gate's node gets a lower sequence number than the TE op's own node (not the
    views above it), so autograd runs it after the op's backward has recorded the stage's event."""
    if BWD_MODE == "auto":
        return shared_output
    gated = _BackwardGate.apply(shared_output, events)
    seq = _fused_op_sequence_nr(moe_output)
    if gated.grad_fn is not None and seq is not None and seq > 0:
        gated.grad_fn._set_sequence_nr(seq - 1)
    return gated

