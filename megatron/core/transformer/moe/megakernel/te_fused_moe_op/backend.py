# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""NCCL EP dispatch, grouped experts, and combine via Transformer Engine FusedMoE.

Supports latent MoE (dispatches the moe_latent_size representation), SiTU-GLU
(via ScaledSiTUGLU), BF16/MXFP8 transport, discrete weights, and optional op reuse.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.distributed import ProcessGroup

from megatron.core.extensions.transformer_engine import (
    TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT,
    _get_fp8_autocast_for_quant_recipe,
    _get_fp8_autocast_recipe_for_quant_params,
)
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.transformer.moe.megakernel.backend import MegakernelBackend
from megatron.core.transformer.moe.megakernel.route_adapter import routing_map_to_indices
from megatron.core.utils import is_te_min_version

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig

# TE_MOE_REUSE_OP=1 builds the dispatch/MLP/combine op chain once per layer and
# swaps the EpBuffer per call instead of rebuilding it at every forward.
_REUSE_OP = os.environ.get("TE_MOE_REUSE_OP", "0") == "1"


def ep_hidden_dim(config: TransformerConfig) -> int:
    """The hidden size the backend dispatches: the latent size for a latent MoE."""
    return config.moe_latent_size or config.hidden_size


class TEFusedMoEOp(MegakernelBackend):
    """Compose TE operations while native MCore experts own all trainable parameters."""

    def __init__(
        self,
        *,
        config: TransformerConfig,
        ep_group: ProcessGroup,
        routed_experts: nn.Module,
        shared_experts: nn.Module | None,
        num_local_experts: int,
    ) -> None:
        super().__init__()
        if not is_te_min_version("2.21.0"):
            raise ImportError(
                "moe_megakernel_backend='te' requires Transformer Engine 2.21.0 or newer"
            )
        if ep_group.size() < 2:
            raise ValueError("The TE MoE backend requires at least two expert-parallel ranks")
        self.config = config
        self.ep_group = ep_group
        self.num_local_experts = num_local_experts
        self.offload_fused_moe_op = (
            config.fine_grained_activation_offloading and "fused_moe_op" in config.offload_modules
        )
        self._native_experts = (routed_experts, shared_experts)
        self._mega_op = None
        self._ep_config = None
        self.is_first_microbatch = True
        self._weight_epoch = 0

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Native expert modules own the canonical checkpoint entries."""
        return {}

    def _invalidate_weight_cache(self) -> None:
        """Reset microbatch tracking on state/device updates."""
        self.is_first_microbatch = True
        self._weight_epoch += 1

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Invalidate derived weight caches when checkpoint weights are loaded."""
        del state_dict, prefix, local_metadata, strict
        del missing_keys, unexpected_keys, error_msgs
        self._invalidate_weight_cache()

    def _apply(self, fn, recurse=True):
        """Invalidate derived weight caches on device/dtype transfers."""
        out = super()._apply(fn, recurse=recurse)
        self._invalidate_weight_cache()
        return out

    def invalidate_ep_bootstrap(self) -> None:
        """Discard per-layer state before the runner releases the shared EP context."""
        self._ep_config = None
        self._mega_op = None
        self._invalidate_weight_cache()

    def _initialize_ep(self, num_tokens: int) -> None:
        """Size the NCCL EP context once and verify its explicit process-group owner."""
        from transformer_engine.common.recipe import MXFP8BlockScaling
        from transformer_engine.pytorch import ep

        if self._ep_config is not None:
            if not ep.is_ep_bootstrapped() or ep.get_ep_group() is not self.ep_group:
                raise RuntimeError("The TE MoE NCCL EP context was finalized or replaced")
            return
        options = self.config.moe_megakernel_backend_config or {}
        settings = getattr(ep, "_BOOTSTRAP_SETTINGS", None)
        if "max_tokens_per_rank" in options:
            max_tokens = options["max_tokens_per_rank"]
        elif settings is not None:
            max_tokens = settings["max_tokens_per_rank"]
        else:
            bound = torch.tensor(num_tokens, device="cuda", dtype=torch.int64)
            torch.distributed.all_reduce(
                bound, op=torch.distributed.ReduceOp.MAX, group=self.ep_group
            )
            max_tokens = int(bound.item())
        max_tokens = max(64, max_tokens + -max_tokens % 64)
        alignment = TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT
        capacity = None
        if self.config.moe_expert_rank_capacity_factor is not None:
            capacity = int(
                max_tokens
                * self.config.moe_router_topk
                * self.config.moe_expert_rank_capacity_factor
            )
            capacity += -capacity % alignment
        if not ep.is_ep_bootstrapped():
            sm_config = ep.EpSmConfig(
                # Optional NCCL EP SM budgets for dispatch and combine (0 / unset:
                # inherit max_num_sms; backward inherits forward unless overridden). FusedMoE's GEMMs
                # take the other SMs of each overlapped call.
                dispatch_fwd_num_sms=int(os.environ.get("TE_MOE_EP_DISPATCH_SMS", "0")),
                combine_fwd_num_sms=int(os.environ.get("TE_MOE_EP_COMBINE_SMS", "0")),
                dispatch_bwd_num_sms=int(os.environ.get("TE_MOE_EP_DISPATCH_BWD_SMS", "0")),
                combine_bwd_num_sms=int(os.environ.get("TE_MOE_EP_COMBINE_BWD_SMS", "0")),
            )
            ep.ep_bootstrap(
                self.ep_group,
                num_experts=self.config.num_moe_experts,
                max_tokens_per_rank=max_tokens,
                hidden_dim=ep_hidden_dim(self.config),
                num_topk=self.config.moe_router_topk,
                recv_capacity_per_rank=capacity,
                max_num_sms=self.config.moe_flex_dispatcher_num_sms or 0,
                zero_copy=False,
                drop_on_overflow=False,
                sm_config=sm_config,
            )
        if ep.get_ep_group() is not self.ep_group or ep.get_ep_drop_on_overflow():
            raise RuntimeError("The TE MoE backend requires its own non-dropping NCCL EP context")
        settings = getattr(ep, "_BOOTSTRAP_SETTINGS", None)
        expected = {
            "top_k": self.config.moe_router_topk,
            "hidden_dim": ep_hidden_dim(self.config),
            "num_local_experts": self.num_local_experts,
            "max_tokens_per_rank": max_tokens,
            "recv_capacity_per_rank": capacity,
            "zero_copy": False,
        }
        if settings is None or any(settings.get(name) != value for name, value in expected.items()):
            raise RuntimeError("TE MoE layers must use matching process-wide NCCL EP settings")
        self._ep_config = ep.EpConfig(
            top_k=self.config.moe_router_topk,
            hidden_dim=ep_hidden_dim(self.config),
            num_local_experts=self.num_local_experts,
            max_tokens_per_rank=max_tokens,
            recv_capacity_per_rank=capacity,
            ep_group=self.ep_group,
            alignment=alignment,
            dispatch_fwd_quant_recipe=(
                MXFP8BlockScaling() if self.config.moe_dispatch_fwd_dtype == "mxfp8" else None
            ),
            combine_bwd_quant_recipe=(
                MXFP8BlockScaling() if self.config.moe_combine_bwd_dtype == "mxfp8" else None
            ),
        )
        self._validate_overlap_transport()

    def _validate_overlap_transport(self) -> None:
        """Fail fast when TE FusedMoE (NVTE_MOE_OVERLAP) will be selected with an unsupported
        MXFP8 + eager + BF16 transport configuration; unfused TE ops remain unrestricted."""
        if not self.config.fp8 or not os.environ.get("NVTE_MOE_OVERLAP"):
            return
        if self._ep_config.recv_capacity_per_rank is not None:
            return
        needs_bf16 = self._ep_config.dispatch_fwd_quant_recipe is None or (
            self.training and self._ep_config.combine_bwd_quant_recipe is None
        )
        if not needs_bf16:
            return
        try:
            from transformer_engine.common.recipe import MXFP8BlockScaling
            from transformer_engine.pytorch.ops.fused.moe_overlap import (
                _moe_overlap_unsupported_reason,
            )
        except ImportError:
            return
        from megatron.core.activations import situlu

        reason = _moe_overlap_unsupported_reason(
            self._ep_config,
            self.config.moe_ffn_hidden_size or self.config.ffn_hidden_size,
            params_dtype=self.config.params_dtype,
            activation="situglu" if self.config.activation_func is situlu else "swiglu",
            glu_interleave_size=self.config.moe_mlp_glu_interleave_size,
            bias=self.config.add_bias_linear,
            single_grouped_weight=self.config.moe_single_grouped_weight,
            recipe=MXFP8BlockScaling(),
            primary_weights_in_fp8=bool(self.config.fp8_param),
        )
        if reason is None:
            raise ValueError(
                "TE FusedMoE (NVTE_MOE_OVERLAP) with BF16 EP transport under MXFP8 requires "
                "fixed receive capacity; set moe_expert_rank_capacity_factor, use mxfp8 "
                "transport, or unset NVTE_MOE_OVERLAP to run unfused TE ops."
            )

    def _make_megamoe_op(self, buffer):
        """Wrap native expert operations in dispatch/combine with internal metadata channels."""
        from transformer_engine.pytorch import ops

        experts, _ = self._native_experts
        experts._grouped_linear_kwargs["split_alignment"] = self._ep_config.alignment
        fc1, activation, fc2 = experts._make_fused_ops()
        dispatch = ops.MoeDispatch(self._ep_config, buffer)
        combine = ops.MoeCombine(self._ep_config, buffer)
        dispatch.set_extra_output_channel(0, "tokens_per_expert", output_to_caller=False)
        dispatch.set_extra_output_channel(1, "routing_weights", output_to_caller=False)
        fc1.set_extra_input_channel(0, "tokens_per_expert")
        activation.set_extra_input_channel(0, "routing_weights")
        fc2.set_extra_input_channel(0, "tokens_per_expert")
        mega_op = ops.Sequential(dispatch, fc1, activation, fc2, combine)
        mega_op.register_forward_pre_hook(experts._make_fused_impl_pre_forward_hook())
        return mega_op

    def forward(
        self,
        hidden_states: torch.Tensor,
        probs: torch.Tensor,
        routing_map: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run NCCL EP and grouped MLP, retaining per-forward routing state for backward."""
        from transformer_engine.pytorch import ep

        if hidden_states.dtype != torch.bfloat16:
            raise TypeError("The TE MoE backend requires BF16 hidden states")
        shape = hidden_states.shape
        tokens = hidden_states.reshape(-1, shape[-1]).contiguous()
        self._initialize_ep(tokens.shape[0])
        config = self._ep_config
        if tokens.shape[0] > config.max_tokens_per_rank:
            raise ValueError(
                "TE MoE input exceeds max_tokens_per_rank; set "
                "moe_megakernel_backend_config['max_tokens_per_rank'] to the per-rank maximum"
            )
        buffer = ep.EpBuffer(
            top_k=config.top_k,
            max_tokens_per_rank=config.max_tokens_per_rank,
            hidden_dim=config.hidden_dim,
            num_local_experts=config.num_local_experts,
            recv_capacity_per_rank=config.recv_capacity_per_rank,
            alignment=config.alignment,
            device=tokens.device,
            dispatch_fwd_quant_recipe=config.dispatch_fwd_quant_recipe,
            combine_bwd_quant_recipe=config.combine_bwd_quant_recipe,
        )
        if _REUSE_OP and self._mega_op is not None:
            # Reuse the op chain across calls; only the per-call
            # EpBuffer changes. FusedMoE saves the buffer of each call in its context for backward.
            (mega_op,) = self._mega_op
            mega_op[0].buffer = buffer
            mega_op[len(mega_op) - 1].buffer = buffer
        else:
            self._mega_op = (self._make_megamoe_op(buffer),)
        (mega_op,) = self._mega_op
        mega_op.train(self.training)
        from megatron.core.transformer.module import is_first_microbatch_tracked

        if is_first_microbatch_tracked(self.config):
            if self.is_first_microbatch:
                self._weight_epoch += 1
                self.is_first_microbatch = False
        weights, indices = routing_map_to_indices(
            probs.reshape(-1, self.config.num_moe_experts).contiguous(),
            routing_map.reshape(-1, self.config.num_moe_experts).contiguous(),
            config.top_k,
            padding_mask,
        )
        experts, shared_experts = self._native_experts
        fc1_recipe = _get_fp8_autocast_recipe_for_quant_params(
            experts.linear_fc1.te_quant_params, experts.linear_fc1.training
        )
        fc2_recipe = _get_fp8_autocast_recipe_for_quant_params(
            experts.linear_fc2.te_quant_params, experts.linear_fc2.training
        )
        if fc1_recipe != fc2_recipe:
            raise ValueError("The TE MoE backend requires matching FC1 and FC2 precision overrides")
        context = (
            nullcontext() if fc1_recipe is None else _get_fp8_autocast_for_quant_recipe(fc1_recipe)
        )
        if self.config.moe_paged_stash:
            from megatron.core.transformer.moe.paged_stash import (
                get_paged_stash_context,
                paged_stash_group_commit,
                paged_stash_group_start,
            )

            tokens = paged_stash_group_start(tokens)
            activation_context = get_paged_stash_context(
                name="megamoe",
                max_num_tokens=config.recv_capacity_per_rank,
                num_tokens_tensor=buffer.total_recv_tokens,
                clone_num_tokens=False,
                avg_num_tokens=int(
                    config.recv_capacity_per_rank / self.config.moe_expert_rank_capacity_factor
                ),
            )
        elif self.offload_fused_moe_op:
            # Fixed-capacity fused MoE activations have stable shapes across microbatches.
            # Reuse pinned CPU buffers only in that case.
            activation_context = off_interface(
                True, tokens, "fused_moe_op", use_cpu_pool=config.recv_capacity_per_rank is not None
            )
        else:
            activation_context = nullcontext()
        with context, activation_context as offloaded_tokens:
            if self.offload_fused_moe_op:
                tokens = offloaded_tokens
            output = mega_op(tokens, indices, weights, indices).view(shape)
        if self.config.moe_paged_stash:
            output = paged_stash_group_commit(output, name="megamoe")
        elif self.offload_fused_moe_op:
            output = activation_context.group_offload(
                output, delay_offload=self.config.delay_offload_until_cuda_graph
            )
        if shared_experts is not None:
            output = output + shared_experts(hidden_states)
        return output
