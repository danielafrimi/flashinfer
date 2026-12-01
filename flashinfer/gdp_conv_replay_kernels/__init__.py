# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gated delta product (GDP) speculative-decode replay: `gdp_conv_replay` runs one decode step of a GDP layer after
in_proj (the causal conv with fused gating, then the replay recurrence) and picks its kernels by T and B.

Modules: op.py (the entry point), dispatch.py (which kernels per T and B), conv.py (ring-aware conv), gdp.py (replay
GDP), pair.py (the separate conv -> GDP pair as one compiled host function), fused.py (conv + GDP in one kernel, any T
and batch), gated_norm.py (the optional gated RMSNorm), materialize.py (prefix-caching state publish), gdp_stages.py /
conv_math.py (code shared by them), host.py / ops.py / _ptx.py / _umma.py (launch policy, memory helpers, inline PTX,
tcgen05 helpers).

Callers import gdp_conv_replay and the sizing helpers ring_slots, conv_state_rows, base_modulus and workspace_bytes.
gated_rmsnorm is the op's gated RMSNorm for rows outside the op (e.g. after prefill). Prefix caching uses
gdp_conv_replay_materialize with the tables of gdp_conv_replay_materialize_tables. The kernels need an sm_100a /
sm_103a GPU (B200 / B300), the CUTLASS CuTe DSL and FlashInfer."""
from .materialize import (GdpConvReplayMaterializeTables, gdp_conv_replay_materialize,
                          gdp_conv_replay_materialize_tables)
from .op import (DEFAULT_RING_LAYOUT, RING_LAYOUTS, base_modulus, conv_state_rows, gated_rmsnorm, gdp_conv_replay,
                 ring_slots, workspace_bytes)

__all__ = ["gdp_conv_replay", "gated_rmsnorm", "conv_state_rows", "ring_slots", "base_modulus", "workspace_bytes",
           "RING_LAYOUTS", "DEFAULT_RING_LAYOUT",
           "gdp_conv_replay_materialize", "gdp_conv_replay_materialize_tables", "GdpConvReplayMaterializeTables"]
