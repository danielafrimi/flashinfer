# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaProduct (GDP) speculative-decode replay: the conv + recurrence step after in_proj.

``gdp_conv_replay`` runs one decode step of a GDP layer after its in_proj GEMM: the causal conv of the step's draft
tokens (gates computed from the raw in_proj logits), then the replay recurrence on each request's checkpoint and
history rings. It picks a fused conv + GDP kernel or a conv -> GDP pair (PDL) by T, B * H and the GPU. Its docstring
is the full contract. ``ring_slots``, ``conv_state_rows`` and ``base_modulus`` size the caller's rings and conv state;
``workspace_bytes`` sizes the optional ``workspace`` of the conv -> GDP pair. With ``gated_norm=(z, weight, eps)`` the
op also applies the layer's gated RMSNorm to its output; ``gated_rmsnorm`` applies the same norm (same kernel and
bytes) to rows outside the op, e.g. after prefill.

``gdp_conv_replay_materialize`` is the prefix-caching counterpart (like ``flashinfer.mamba.replayssm_materialize`` for
Mamba-2): it publishes a request's state at a history position (its checkpoint replayed through the first m history
entries) and the conv window copy into another pool slot, all layers in one call. Its pointer / stride tables come from
``gdp_conv_replay_materialize_tables``.

The kernels (CuTe DSL, sm_100a / sm_103a) live in ``flashinfer/gdp_conv_replay_kernels/``; see its ``README.md`` and
``KERNELS.md``. Framework integration notes: ``docs/design_docs/gdp_conv_replay/``.
"""

from .api_logging import flashinfer_api
from .gdp_conv_replay_kernels import materialize as _materialize
from .gdp_conv_replay_kernels import op as _op
from .gdp_conv_replay_kernels.materialize import (
    GdpConvReplayMaterializeTables,
    gdp_conv_replay_materialize_tables,
)
from .gdp_conv_replay_kernels.op import (
    DEFAULT_RING_LAYOUT,
    RING_LAYOUTS,
    base_modulus,
    conv_state_rows,
    ring_slots,
    workspace_bytes,
)

# The op itself, registered as a FlashInfer API (FLASHINFER_LOGLEVEL logging); no wrapper at log level 0.
gdp_conv_replay = flashinfer_api(_op.gdp_conv_replay)
gdp_conv_replay_materialize = flashinfer_api(_materialize.gdp_conv_replay_materialize)
# The op's gated RMSNorm (gated_norm=) for rows outside the op, e.g. after prefill: same kernel and bytes.
gated_rmsnorm = flashinfer_api(_op.gated_rmsnorm)

__all__ = [
    "gdp_conv_replay",
    "gated_rmsnorm",
    "ring_slots",
    "conv_state_rows",
    "base_modulus",
    "workspace_bytes",
    "RING_LAYOUTS",
    "DEFAULT_RING_LAYOUT",
    "gdp_conv_replay_materialize",
    "gdp_conv_replay_materialize_tables",
    "GdpConvReplayMaterializeTables",
]
