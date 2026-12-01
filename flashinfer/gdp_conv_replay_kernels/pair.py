# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The separate conv -> GDP pair as one compiled host function: one TVM-FFI call checks every tensor of both kernels
(dtype, shape, strides, alignment, device) before either launches, then launches the conv and the GDP on the current
torch stream (ab, the gate-logit view the conv reads through x at ab_offset, is passed only to be checked). The
conv's pointer arguments and the GDP's intermediate tensors (q, v, log_alpha, beta) are derived in
the host function from the tensors and one workspace; the kernels are the conv's and the GDP's own (same objects,
same arguments, same SASS as their separate builds).

Workspace layout (workspace_layout): q [B, T, H, 128] FP16 as the conv's q_buf [B, H, T, 128], v [B, T, H, 3, 64] FP16
as v_buf [B, H, T, 192], log_alpha [B, T, H] FP32, beta [B, T, H, 3] FP32, each region at a 256-B aligned offset."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float16, Float32, Int32

from .conv_math import DK, DV, NU

WORKSPACE_ALIGN = 256


def _round(n):
    return -(-n // WORKSPACE_ALIGN) * WORKSPACE_ALIGN


def workspace_layout(batch_size, tokens, heads):
    """Byte offsets of q, v, log_alpha and beta in the separate pair's workspace, and its total size in bytes."""
    sizes = (batch_size * tokens * heads * DK * 2, batch_size * tokens * heads * NU * DV * 2,
             batch_size * tokens * heads * 4, batch_size * tokens * heads * NU * 4)
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += _round(size)
    return tuple(offsets), total


class SeparatePair:
    """conv_kernel (conv.RingConvKernel) then gdp_kernel (gdp.GdpReplayKernel) for B requests, T tokens, H heads;
    gate_vec: the conv's gate-prep form (a_log / dt_bias 8-B aligned vectors, else 4-B words)."""

    def __init__(self, conv_kernel, gdp_kernel, batch_size, tokens, heads, gate_vec, norm_kernel=None):
        self.conv_kernel, self.gdp_kernel = conv_kernel, gdp_kernel
        # gated norm: in the GDP's epilogue (gdp_kernel built with gated_norm_eps; it takes norm_z / norm_w), or
        # norm_kernel (gated_norm.GatedNormKernel) launched after the GDP (the "standalone" placement), or neither.
        self.norm_kernel = norm_kernel
        self.batch_size, self.tokens, self.heads = batch_size, tokens, heads
        self.gate_vec = bool(gate_vec)
        self.offsets, self.workspace_bytes = workspace_layout(batch_size, tokens, heads)

    def _region(self, workspace, index, dtype, shape, stride):
        ptr = cute.make_ptr(dtype, workspace.iterator.toint() + self.offsets[index], cute.AddressSpace.gmem,
                            assumed_align=16)
        return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

    @cute.jit
    def __call__(self, x, ab, conv_weight, conv_state, k_ring, state_indices, conv_state_indices, base, hist_len,
                 valid_len, bank_words, gate_params, workspace, state, out, fresh_u, u_ring, g_ring, seed,
                 scale: Float32, items: Int32, heads: Int32, x_pitch: Int32, lookahead: Int32, ab_offset: Int32,
                 gate_prep_ctas: Int32, flush_min: Int32, stream, norm_z=None, norm_w=None):
        B, T, H = self.batch_size, self.tokens, self.heads
        q = self._region(workspace, 0, Float16, (B, T, H, DK), (H * T * DK, DK, T * DK, 1))
        v = self._region(workspace, 1, Float16, (B, T, H, NU, DV), (H * T * NU * DV, NU * DV, T * NU * DV, DV, 1))
        log_alpha = self._region(workspace, 2, Float32, (B, T, H), (T * H, H, 1))
        beta = self._region(workspace, 3, Float32, (B, T, H, NU), (T * H * NU, H * NU, NU, 1))

        def ptr(t, dtype, align=16, offset=0):
            return cute.make_ptr(dtype, t.iterator.toint() + offset, cute.AddressSpace.gmem, assumed_align=align)

        gate_align = 8 if cutlass.const_expr(self.gate_vec) else 4
        self.conv_kernel(ptr(x, Int32), ptr(conv_weight, Int32), ptr(conv_state, Int32), ptr(q, Float16),
                         ptr(k_ring, Float16), ptr(v, Float16), ptr(state_indices, Int32),
                         ptr(conv_state_indices, Int32), ptr(base, Int32), ptr(hist_len, Int32), ptr(valid_len, Int32),
                         ptr(bank_words, Int32), scale, items, heads, x_pitch, lookahead, ab_offset,
                         ptr(gate_params, Float32, gate_align), ptr(gate_params, Float32, gate_align, 4 * H),
                         ptr(log_alpha, Float32), ptr(beta, Float32), gate_prep_ctas, stream)
        if cutlass.const_expr(self.norm_kernel is None):
            self.gdp_kernel(q, v, log_alpha, beta, state, state_indices, out, fresh_u, k_ring, u_ring, g_ring,
                            hist_len, bank_words, valid_len, seed, flush_min, stream, norm_z, norm_w)
        else:
            self.gdp_kernel(q, v, log_alpha, beta, state, state_indices, out, fresh_u, k_ring, u_ring, g_ring,
                            hist_len, bank_words, valid_len, seed, flush_min, stream)
            self.norm_kernel(out, norm_z, norm_w, valid_len, state_indices, stream)


_COMPILED = {}      # (conv key, GDP key, tensor layouts, gate_vec) -> compiled SeparatePair


def prepare_pair(conv_key, conv_kernel, gdp_key, gdp_kernel, tensors, batch_size, tokens, heads, gate_vec, arch,
                 norm=(), norm_key=None, norm_kernel=None):
    """The compiled SeparatePair (TVM-FFI, env stream) for these kernels and tensors (SeparatePair.__call__ order;
    compiled on first use). gate_params (tensors[11]) is assumed 8-B aligned with gate_vec, else 4-B; every other
    tensor 16-B. norm: the gated norm's (z, weight), passed last (after flush_min) to the epilogue norm or, with
    norm_kernel (its compile key norm_key), to the standalone norm kernel."""
    from cutlass.cute.runtime import from_dlpack
    from .host import compile_ffi, env_stream, ffi_views
    key = (conv_key, gdp_key, tuple((t.shape, t.stride(), t.dtype) for t in tensors + tuple(norm)), bool(gate_vec),
           norm_key)
    if key not in _COMPILED:
        views = [from_dlpack(t, assumed_align=(8 if gate_vec else 4) if i == 11 else 16, enable_tvm_ffi=True)
                 for i, t in enumerate(tensors)]
        _COMPILED[key] = compile_ffi(SeparatePair(conv_kernel, gdp_kernel, batch_size, tokens, heads, gate_vec,
                                                  norm_kernel),
                                     arch, *views, Float32(0.0), *(Int32(0) for _ in range(6)), Int32(9), env_stream(),
                                     *ffi_views(norm))
    return _COMPILED[key]
