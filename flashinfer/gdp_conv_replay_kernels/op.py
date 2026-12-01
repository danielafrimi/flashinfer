# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gdp_conv_replay`: one speculative-decode step of a gated delta product (GDP) layer's conv + recurrence, after
in_proj, under the replay contract (see the function docstring)."""
from __future__ import annotations

import math
import os

import torch

from . import conv as _conv
from . import fused as _fused
from . import gdp as _gdp
from . import pair as _pair
from .conv import prepare_conv
from .conv_math import C_HEAD, DK, DV, NU, SILU_MODES
from .dispatch import CONV_STATE_ROWS, select_kernels
from .fused import prepare_fused
from .gdp import prepare_gdp
from .gdp_stages import STATE_DTYPES, min_ring_slots
from .gated_norm import PLACEMENTS, GatedNormKernel, GatedRmsNormKernel, standalone_kernel
from .host import (check_conv_inputs, check_gated_norm, check_gdp_tensors, compile_arch, compile_ffi, env_stream,
                   is_aligned_strided)
from .pair import prepare_pair, workspace_layout

__all__ = ["gdp_conv_replay", "gated_rmsnorm", "conv_state_rows", "ring_slots", "base_modulus", "workspace_bytes",
           "RING_LAYOUTS", "DEFAULT_RING_LAYOUT"]

RING_LAYOUTS = ("banked", "canonical")          # the accepted ring_layout values
DEFAULT_RING_LAYOUT = "banked"
_SESSION_RING_LAYOUT = None
# GDP_NC_VALIDATE=1: every call takes the full path (all host checks, the dispatch, the compile-cache lookup) instead of
# the cached launcher of an already validated call form (_Launcher). Debugging aid; the default fast path skips no check
# that guards memory or results (_Launcher). Read at import; tests may set VALIDATE directly.
VALIDATE = os.environ.get("GDP_NC_VALIDATE", "0") == "1"
_LAUNCHERS = {}         # route key (_route_key) -> _Launcher of the last validated call of that form
_PLAIN = (bool, int, float, str, type(None), type)     # option types a launcher may be cached for


def _ring_layout(name):
    """The layout name; ValueError for an unknown one."""
    if name not in RING_LAYOUTS:
        raise ValueError(f"ring_layout: one of {RING_LAYOUTS}")
    return name


def ring_slots(tokens: int, ring_layout: str = DEFAULT_RING_LAYOUT) -> int:
    """K / U / g ring slots R to allocate per (pool slot, head) for steps of up to `tokens` (T) tokens (the minimum;
    any larger R works). A step flushes iff hist_len >= flush_min (<= 9), so hist_len <= 8 + T at step start.
    canonical: 8 + 2T (T8 24, T4 16, T1 10): the P history slots and the T appended ones are distinct.
    banked: two banks of 8 + T, R = 2 (8 + T) (T8 32, T4 24, T1 18).
    Rings shared by steps of different T: allocate for the largest T (the layout does not depend on T).
    ValueError for tokens outside 1..8 or an unknown layout."""
    ring_layout = _ring_layout(ring_layout)
    if not 1 <= int(tokens) <= 8:
        raise ValueError("tokens 1..8")
    return min_ring_slots(int(tokens), ring_layout)


def base_modulus(ring: int, conv_rows: int, ring_layout: str = DEFAULT_RING_LAYOUT) -> int:
    """The modulus M the caller wraps `base` at, from the allocated K ring R (k_ring.shape[2]) and conv-state rows R_c
    (conv_state.shape[1]): canonical lcm(R, R_c) (base serves both rings: K slot base mod R, conv row base mod R_c);
    banked R_c (base positions the conv state only). Depends on the allocations, not on T. ValueError for an unknown
    layout."""
    ring_layout = _ring_layout(ring_layout)
    return int(conv_rows) if ring_layout == "banked" else math.lcm(int(ring), int(conv_rows))


def _claim_ring_layout(ring_layout):
    """One ring layout per process: the rings a step writes are read by the next step's kernels, so every kernel of a
    serving process must use the same layout (mixing them would misread the history)."""
    global _SESSION_RING_LAYOUT
    if _SESSION_RING_LAYOUT is None:
        _SESSION_RING_LAYOUT = ring_layout
    if _SESSION_RING_LAYOUT != ring_layout:
        raise ValueError(f"ring_layout={ring_layout!r}, but this process already runs ring_layout="
                         f"{_SESSION_RING_LAYOUT!r}; one ring layout per process")


def _reset_ring_layout_claim():
    """Tests / benchmarks only: forget the process's ring layout (the caller owns the consistency of its rings) and the
    cached launchers (so a test's patched dispatch or kernel options take effect)."""
    global _SESSION_RING_LAYOUT
    _SESSION_RING_LAYOUT = None
    _clear_launchers()


def _clear_launchers():
    """Tests only: forget the cached launchers. A launcher holds its compiled functions, so code that changes a kernel's
    compile-time behaviour in place (a patched kernel class attribute with the compile cache cleared in place) calls
    this before and after; a replaced compile-cache dict or select_kernels is detected by the launcher itself."""
    _LAUNCHERS.clear()


def conv_state_rows(tokens: int) -> int:
    """Conv-state ring rows R_c to allocate for drafts of `tokens` (T) tokens: 4 at T1-2, 8 at T3-6, 12 at T7-8, the
    sizes the dispatch tables were tuned with. Any R_c >= T + 2 works: the conv position base + hist_len + 3 is reduced
    mod R_c in-kernel, and base wraps at base_modulus(R, R_c), a multiple of R_c, so it stays continuous across
    flushes. A conv-state pool shared by steps of different T needs R_c >= T + 2 for the largest T: allocate
    max(conv_state_rows(T)) over those T (12 covers every T). ValueError for tokens outside 1..8."""
    if int(tokens) not in CONV_STATE_ROWS:
        raise ValueError("tokens 1..8")
    return CONV_STATE_ROWS[int(tokens)]


_RMSNORM_COMPILED = {}      # (capability, heads, strides, eps, pdl, lanes) -> compiled GatedRmsNormKernel


def gated_rmsnorm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor | None = None,
                  enable_pdl: bool = True) -> torch.Tensor:
    """The gated RMSNorm per 64-wide head, as gdp_conv_replay's gated_norm computes it (the standalone placement's
    kernel and arithmetic, so the same bytes), for rows outside the op, e.g. after prefill:

        y = silu(z) x,   out = RN_bf16(y / sqrt(mean(y^2) + eps) weight)   per (row, head) over 64 values

    x, z: BF16 [rows, heads, 64] (or [rows, 64 * heads]) on the current CUDA device, unit stride over the 64 * heads
    values, 16-B aligned base and row stride (z may be the gate columns of the in_proj output). weight: BF16
    [64 * heads], contiguous, 16-B aligned. eps: a float >= 0 (compiled in). out: like x, allocated contiguous if None;
    it may be x itself, but must not otherwise overlap x or z. rows * heads < 2^28. enable_pdl: launch with
    programmatic dependent launch (the kernel waits for its predecessor before its loads). Compiles on first use per
    head count, row strides, eps and enable_pdl (rows is a run-time extent; two lane layouts by size). Returns out."""
    shape = tuple(x.shape)
    if x.dim() == 3 and shape[2] == 64 and shape[1] > 0:
        heads = shape[1]
    elif x.dim() == 2 and shape[1] % 64 == 0 and shape[1] > 0:
        heads = shape[1] // 64
    else:
        raise ValueError("gated_rmsnorm x must be BF16 [rows, heads, 64] or [rows, 64 * heads] with heads >= 1")
    rows = shape[0]
    if rows * heads >= 1 << 28:
        raise ValueError("gated_rmsnorm: rows * heads must be < 2^28")
    flat = lambda t: t if t.dim() == 2 else t.flatten(1)  # noqa: E731

    def ok(t):
        return (isinstance(t, torch.Tensor) and t.dtype == torch.bfloat16 and t.device == x.device
                and tuple(t.shape) in ((rows, 64 * heads), (rows, heads, 64))
                and (t.dim() == 2 or t.stride(1) == 64) and is_aligned_strided(t))

    if x.device.type != "cuda" or x.device.index != torch.cuda.current_device():
        raise ValueError("gated_rmsnorm x must be on the current CUDA device")
    if out is None:
        out = torch.empty(shape, dtype=torch.bfloat16, device=x.device)
    for name, t in (("x", x), ("z", z), ("out", out)):
        if not ok(t):
            raise ValueError(f"gated_rmsnorm {name} must be a BF16 [{rows}, {heads}, 64] (or [{rows}, {64 * heads}]) "
                             "tensor on x's device with unit stride over each row's values and a 16-B aligned base and "
                             "row stride")
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (64 * heads,) \
            or not weight.is_contiguous() or weight.data_ptr() % 16 or weight.device != x.device:
        raise ValueError(f"gated_rmsnorm weight must be a contiguous, 16-B aligned BF16 [{64 * heads}] tensor on x's "
                         "device")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not 0.0 <= float(eps) < float("inf"):
        raise ValueError("gated_rmsnorm eps must be a finite float >= 0")
    if rows == 0:
        return out
    tensors = (flat(x), flat(z), weight, flat(out))
    capability = torch.cuda.get_device_capability(x.device)
    lanes = 4 if rows * heads >= GatedNormKernel.FOUR_LANES_FROM_ROWS else 8
    strides = tuple(t.stride(0) for t in (tensors[0], tensors[1], tensors[3]))
    key = (capability, heads, strides, float(eps), bool(enable_pdl), lanes)
    fn = _RMSNORM_COMPILED.get(key)
    if fn is None:
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_tensor
        n = cute.sym_int32()
        views = [make_fake_tensor(cutlass.BFloat16, (n, 64 * heads), (stride, 1), assumed_align=16)
                 for stride in strides]
        views.insert(2, make_fake_compact_tensor(cutlass.BFloat16, (64 * heads,), assumed_align=16))
        fn = _RMSNORM_COMPILED[key] = compile_ffi(GatedRmsNormKernel(heads, eps, bool(enable_pdl), lanes),
                                                  compile_arch(capability), *views, env_stream())
    fn(*tensors)
    return out


def workspace_bytes(tokens: int, batch_size: int, heads: int) -> int:
    """Bytes of the optional `workspace` of a step of T tokens, B requests and H heads: the separate pair's
    intermediates (q, v, gate values; pair.workspace_layout). A larger workspace also works; the fused kernel uses
    none."""
    if not 1 <= int(tokens) <= 8:
        raise ValueError("tokens 1..8")
    return workspace_layout(int(batch_size), int(tokens), int(heads))[1]


def _check_call(x, ab, conv_weight, conv_state, conv_state_indices, state, state_indices, out, fresh_u, k_ring, u_ring,
                g_ring, hist_len, base, valid_len, seed, ring_bank, *, flush_min, tokens, heads):
    """The host checks every path shares, run before anything is claimed or launched: the conv inputs, the replay
    state, rings and metadata (any state dtype; the dtype picks the path), 16-B aligned metadata and logits (every
    kernel loads them through 16-B aligned pointers), and x on the current CUDA device (the kernels launch on the
    current device's stream and their compile caches are per architecture, not per device)."""
    batch_size = state_indices.shape[0]
    check_conv_inputs(x, conv_weight, conv_state, tokens, heads)
    check_gdp_tensors(batch_size, heads, state, state_indices, out, fresh_u, k_ring, u_ring, g_ring, hist_len, base,
                      valid_len, seed, flush_min=flush_min, tokens=tokens, write_fresh_u=False,
                      state_dtypes=STATE_DTYPES)
    if conv_state_indices.dtype != torch.int32 or tuple(conv_state_indices.shape) != (batch_size,) \
            or not conv_state_indices.is_contiguous() or conv_state_indices.device != x.device:
        raise ValueError("conv_state_indices must be a contiguous int32 [B] tensor on x's device")
    metadata = (state_indices, conv_state_indices, base, hist_len, valid_len, seed) + (
        () if ring_bank is None else (ring_bank,))
    if any(t.data_ptr() % 16 for t in metadata) or ab.data_ptr() % 16 or out.data_ptr() % 16:
        raise ValueError("state_indices, conv_state_indices, base, hist_len, valid_len, seed, ring_bank, ab and out "
                         "must be 16-B aligned")
    if x.device.index != torch.cuda.current_device():
        raise ValueError(f"x is on {x.device}, the current CUDA device is {torch.cuda.current_device()}: call under "
                         "torch.cuda.device(x.device)")


def _unused_fresh_u(batch_size, tokens, heads, device):
    # The kernels' diagnostic FP32 U output (write_fresh_u=False never writes it): a zero-stride view of one word.
    return torch.empty(1, dtype=torch.float32, device=device).as_strided((batch_size, tokens, heads, NU, DV),
                                                                         (0,) * 5)


def _workspace_views(workspace, batch_size, tokens, heads):
    """The separate pair's intermediates in `workspace` (pair.workspace_layout), as the conv writes them: q_buf
    [B, H, T, 128] and v_buf [B, H, T, 192] FP16, log_alpha [B, T, H] and beta [B, T, H, 3] FP32."""
    (q_at, v_at, la_at, beta_at), _ = workspace_layout(batch_size, tokens, heads)

    def region(at, dtype, shape):
        count = math.prod(shape)
        return workspace[at:at + count * dtype.itemsize].view(dtype).view(shape)

    return (region(q_at, torch.float16, (batch_size, heads, tokens, DK)),
            region(v_at, torch.float16, (batch_size, heads, tokens, NU * DV)),
            region(la_at, torch.float32, (batch_size, tokens, heads)),
            region(beta_at, torch.float32, (batch_size, tokens, heads, NU)))


def _workspace_ok(workspace, need, device):
    """A caller workspace: contiguous 16-B aligned uint8 [>= need] on `device` (the fused kernel uses none, but every
    path accepts the same arguments)."""
    return (workspace.dtype == torch.uint8 and workspace.dim() == 1 and workspace.stride(0) == 1
            and workspace.shape[0] >= need and workspace.device == device and workspace.data_ptr() % 16 == 0)


def _route_key(x, gate_params, state, k_ring, conv_state, state_indices, flush_min, stochastic_rounding, out,
               zero_inactive_out, fused, silu, pdl, ring_layout, ring_bank, null_block_id, workspace, gated_norm,
               gated_norm_placement, launch_dependents):
    """The cheap part of a call's form that picks its launcher: T, B, H, device, state dtype, the ring and conv-state
    shapes and every option. Tensor strides, dtypes and the other shapes are checked by the launcher (_Launcher)."""
    return (x.shape, x.stride(), x.device, state_indices.shape, gate_params.shape, state.dtype, k_ring.shape,
            conv_state.shape, flush_min, stochastic_rounding, out is None, zero_inactive_out, fused, silu, pdl,
            ring_layout, ring_bank is None, workspace is None, null_block_id, type(null_block_id),
            gated_norm is None, None if gated_norm is None else len(gated_norm),
            None if gated_norm is None else gated_norm[2], None if gated_norm is None else type(gated_norm[2]),
            gated_norm_placement, launch_dependents, type(launch_dependents))


class _Launcher:
    """The launch of one validated call form (the last call through the full path with that _route_key), reused while
    a later call provably has the same form, so it repeats none of the full path's work: checks, dispatch, compile-key
    build, cache lookup, views. Every check of the full path still holds for the reused launch:

    - One compiled TVM-FFI function per call: the fused kernel, or the separate pair (pair.SeparatePair: conv, then
      GDP, from one host function). It checks each tensor's dtype, shape, strides, alignment and device (one device
      for all) against the layouts the full path validated, before anything launches; a mismatch raises ValueError /
      TypeError there and the call falls back to the full path, which raises the op's own error or validates and
      compiles the new form. Those checks accept unsigned for signed integer dtypes, so the metadata dtypes are
      compared here; they skip the stride of a size-1 dimension, which addresses nothing (e.g. ab's row stride at
      B * T = 1, where the full path still requires x's).
    - Checked here: x on the current CUDA device, ab a view of x's allocation at a valid offset (separate: the validated
      one, which the conv reads through x; the pair's compiled checks cover ab's own layout), the process's ring
      layout, the gate-parameter alignment that picked the conv's gate-prep form, the workspace dtype, and that the
      compile cache (fused._COMPILED / pair._COMPILED) and the op's select_kernels were not replaced (tests). Scalars
      are in the route key.
    One launcher per route key: calls that alternate two valid layouts of one route (e.g. two state pools with different
    slot strides) take the full path each time (correct, not fast)."""

    __slots__ = ("fused", "select", "caches", "fresh_u", "last", "out_shape", "ab_min", "ab_diff", "fn", "ints",
                 "workspace_bytes", "gate_vec", "vec_shape", "int_dtypes")

    def launch(self, x, ab, conv_weight, conv_state, conv_state_indices, gate_params, state, k_ring, u_ring, g_ring,
               state_indices, base, hist_len, valid_len, seed, scale, flush_min, out, ring_layout, ring_bank,
               workspace, gated_norm):
        """Launch with this call's tensors; returns out, or None when the call must take the full path instead.
        gated_norm: its z and weight are checked by the compiled function (dtype, shape, strides, alignment, device)
        like every other tensor; eps and the tuple's form are in the route key."""
        norm = () if gated_norm is None else (gated_norm[0], gated_norm[1])
        # int32 / int64 metadata exactly (the compiled checks also accept uint32 / uint64)
        if select_kernels is not self.select or _SESSION_RING_LAYOUT != ring_layout \
                or x.device.index != torch.cuda.current_device() \
                or ab.untyped_storage().data_ptr() != x.untyped_storage().data_ptr() \
                or self.int_dtypes != (conv_state_indices.dtype, state_indices.dtype, base.dtype, hist_len.dtype,
                                       valid_len.dtype, seed.dtype) + (() if ring_bank is None else (ring_bank.dtype,)):
            return None
        ab_diff = ab.data_ptr() - x.data_ptr()
        bank = base if ring_bank is None else ring_bank
        if self.fused:
            if _fused._COMPILED is not self.caches or ab_diff < self.ab_min or ab_diff & 1 or (
                    workspace is not None and not _workspace_ok(workspace, self.workspace_bytes, x.device)):
                return None
            if out is None:
                out = torch.empty(self.out_shape, dtype=torch.bfloat16, device=x.device)
            try:
                self.fn(x, conv_weight, conv_state, conv_state_indices, bank, ab, gate_params, state, state_indices,
                        out, self.fresh_u, k_ring, u_ring, g_ring, hist_len, base, valid_len, seed, float(scale),
                        int(flush_min), *norm)
            except (ValueError, TypeError):     # the compiled argument checks (nothing launched)
                return None
            _fused.LAST_LAUNCH.update(self.last[0])
            return out
        if _pair._COMPILED is not self.caches or ab_diff != self.ab_diff \
                or (self.vec_shape and not gate_params.data_ptr() & 7) != self.gate_vec:
            return None
        if workspace is None:
            workspace = torch.empty(self.workspace_bytes, dtype=torch.uint8, device=x.device)
        elif workspace.dtype != torch.uint8 or workspace.dim() != 1:      # (the compiled checks accept int8)
            return None
        elif workspace.shape[0] != self.workspace_bytes:
            workspace = workspace[:self.workspace_bytes]
        if out is None:
            out = torch.empty(self.out_shape, dtype=torch.bfloat16, device=x.device)
        try:
            self.fn(x, ab, conv_weight, conv_state, k_ring, state_indices, conv_state_indices, base, hist_len,
                    valid_len, bank, gate_params, workspace, state, out, self.fresh_u, u_ring, g_ring, seed,
                    float(scale), *self.ints, int(flush_min), *norm)
        except (ValueError, TypeError):         # the compiled argument checks (nothing launched)
            return None
        _conv.LAST_LAUNCH.update(self.last[0])
        _gdp.LAST_LAUNCH.update(self.last[1])
        return out


def gdp_conv_replay(
    x: torch.Tensor,
    ab: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    gate_params: torch.Tensor,
    state: torch.Tensor,
    k_ring: torch.Tensor,
    u_ring: torch.Tensor,
    g_ring: torch.Tensor,
    state_indices: torch.Tensor,
    base: torch.Tensor,
    hist_len: torch.Tensor,
    valid_len: torch.Tensor,
    seed: torch.Tensor,
    *,
    scale: float,
    flush_min: int = 9,
    stochastic_rounding: bool = True,
    out: torch.Tensor | None = None,
    zero_inactive_out: bool = False,
    fused: bool | str | None = None,
    silu: str = "tanh",
    pdl: bool = True,
    ring_layout: str = DEFAULT_RING_LAYOUT,
    ring_bank: torch.Tensor | None = None,
    null_block_id: int = -1,
    workspace: torch.Tensor | None = None,
    gated_norm: tuple | None = None,
    gated_norm_placement: str | None = None,
    launch_dependents: bool = False,
) -> torch.Tensor:
    """One decode step of a GDP layer after in_proj: the causal conv of the step's draft tokens, then the GDP recurrence
    on the replay state. B requests, H heads, T draft tokens per request (1 <= T <= 8, read from the shapes; each T
    compiles its own kernels). Head dims: K / Q 128, V 64, 3 Householder updates (NU) per token. Every (T, B) takes
    the same arguments and expects the same memory contents. The dispatch inside picks kernels and compile-time
    options only.

    H must be even. The in_proj row (772 H BF16 values) needs a 16-B row stride, which the fused kernel's TMA loads
    require; an odd H gives an 8-B-misaligned row and raises ValueError (H per rank must be even). For an odd H per
    rank, pad the in_proj output row to 772 H + 4 values (four zero weight rows or a padded output stride); see
    the integration notes (COMMON.md).

    Per request r and head h, let P = hist_len[r], b = base[r], n = valid_len[r] (accepted + draft tokens this step),
    R = k_ring.shape[2] and R_c = conv_state.shape[1]. R and R_c are compiled in, so the modulo math uses constant
    divisors. The K / U / g ring slots depend on ring_layout:

      ring_layout   history entry t < P      append slot of token t < n                    base wraps at M
      "banked"      S k + t                  S (1 - k) + t if P >= flush_min, else S k + P + t   R_c
      (default)     (S = R / 2, k = ring_bank[r] in {0, 1}: two banks of S >= 8 + T slots; nothing wraps)
      "canonical"   (b + t) mod R            (b + P + t) mod R                             lcm(R, R_c)

    1. Conv (width 4, no bias, SiLU) of the n new tokens against the last 3 tokens of the conv-state ring, rows
       (b + P + i) mod R_c, i = 0..2 (oldest first). K (3 x 128 per token) and Q (128) are L2-normalized in FP32, and
       Q is also multiplied by `scale`. V (3 x 64) is not normalized.
    2. The K window goes into the K ring at the n append slots. The n conv inputs go into the conv-state ring at rows
       (b + P + 3 + t) mod R_c. The kernels compute the conv position b + P + 3 themselves; there is no position
       tensor. All-zero metadata (b = P = 0, banked k = 0) reads rows 0..2 and writes rows 3 and up (see "New
       requests" below).
    3. Gates from the raw logits: beta = sigmoid(b_logit), log_alpha = -exp(A_log) * softplus(a_logit + dt_bias).
    4. The GDP replay: rebuild the state at token P - 1 from the checkpoint and the P history entries, then run the n
       new tokens. out[r, t, h] is the query readout of token t.
    5. Ring appends: the U rows and g (cumulative log decay) of the n tokens go to the append slots.
    6. Flush rule: if P >= flush_min, the old history is folded into the checkpoint (state[slot]) and step 4's window
       starts from that stored checkpoint. The kernels do not update base, hist_len or ring_bank. The caller does,
       after every kernel of the step, from the accepted counts c, with M = base_modulus(R, R_c, ring_layout):

         flush = hist_len >= flush_min
         base = where(flush, (base + hist_len) % M, base)
         ring_bank = ring_bank ^ flush                        # banked only: a flush moves the history to the other bank
         hist_len = where(flush, 0, hist_len) + c

       c must be >= 1 for every active request: with R_c = T + 2, the next step's conv taps are rows this step keeps
       only then. M is a multiple of R_c (and, for canonical, of R), so the conv position base + hist_len + 3 stays
       continuous mod R_c, and the canonical ring slot base + hist_len stays continuous mod R.

    Pool tensors (conv_state, state, k_ring, u_ring, g_ring): each slot's (line's) block is dense in the shape below
    (t[0].is_contiguous()). The slot (dim-0) stride is any multiple of 16 B that is at least the block, the base
    pointer is 16-B aligned, and each tensor may have its own stride. This covers views of vLLM's paged mamba cache
    and of TRT-LLM's [layers, blocks, ssm | conv] pool (test_framework_layouts.py). The slot strides are
    compiled in: one compile per stride set.

    Inputs (CUDA, sm_100 / sm_103; all 16-B aligned):
      x                   BF16 [B*T, >= 704*H] view of the in_proj output at the conv channels, unit column stride, any
                          16-B aligned row stride. Token t of request r is row r*T + t. Channels are in the
                          checkpoint's householder-major order V [3, H, 64] | K [3, H, 128] | Q [H, 128]: for update u
                          and head h, V channels (u H + h) 64 + d and K channels 192 H + (u H + h) 128 + d. vLLM and
                          TRT-LLM keep this order, so no permutation is needed.
      ab                  BF16 [B*T, 4*H] view of the same in_proj rows holding the gate logits: b [3, H] (update u,
                          head h at column u*H + h), then a [H]. Same row stride as x, in the same allocation.
      conv_weight         BF16 [704*H, 4], channel order as x. Column 0 multiplies the oldest tap.
      conv_state          BF16 [lines, R_c, 704*H] ring, token-major, a pool tensor. Allocate R_c = conv_state_rows(T)
                          rows (any R_c >= T + 2 works). Row (position mod R_c) of line conv_state_indices[r] holds
                          the conv input of that token position: the step's token t is position base + hist_len + 3 +
                          t, and its taps are positions base + hist_len + i, i = 0..2. The rows of the n new tokens
                          are updated in place.
      conv_state_indices  int32 [B], the conv-state line of each request. Not read for padding rows.
      gate_params         FP32 [2, H]: row 0 A_log, row 1 dt_bias (stack them once at load time).
      state               FP16, BF16 or FP32 [pool, H, 64, 128] checkpoint (V x K), a pool tensor. Updated in place on
                          flush. See "State dtypes" below.
      k_ring              FP16 [pool, H, R, 3, 128] normalized-K ring. u_ring: FP16 [pool, H, R, 3, 64] U ring.
                          g_ring: FP32 [pool, H, R] cumulative log decay. All three are pool tensors, appended in
                          place. R >= ring_slots(T, ring_layout): banked 2 (8 + T) and even, canonical 8 + 2T. Rings
                          shared by several T are sized for the largest.
      state_indices       int32 [B], the pool slot of each request. A value <= null_block_id marks a padding row:
                          nothing is read or written for it (no slot, no conv-state line), except +0 into its out rows
                          with zero_inactive_out.
      base, hist_len, valid_len  int32 [B]: b, P and n. 0 <= b < M = base_modulus(R, R_c, ring_layout) (banked: b is
                          the conv cursor only). 0 <= P <= min(16, R - T), and banked P <= S; P >= flush_min flushes.
                          1 <= n <= T on active rows.
      seed                int64 [1] on the device: the stochastic-rounding seed of the checkpoint fold. Pass a fresh
                          random value every step (for example torch.randint on the device, generated before graph
                          replay); a constant or a counter correlates the rounding across steps. Only the low 32 bits
                          are read (FP16 state: bits 0-12 and 16-28; BF16: all 32). Ignored with
                          stochastic_rounding=False and with an FP32 state.
      scale               the Q scale (usually 128 ** -0.5).
      flush_min           history length at which a step flushes (1..9, flush_min + T - 1 <= 16).
      stochastic_rounding True: the checkpoint fold rounds FP32 -> FP16 / BF16 stochastically with bits from seed
                          (scheme shared_seed32_keypair_v1: the same bits for every value of the step; the even key of
                          a pair takes the low half-word, the odd key the high one). False: round to nearest. Ignored
                          with an FP32 state, which is never rounded.
      out                 optional contiguous, 16-B aligned BF16 [B, T, H, 64] output on x's device; allocated per call
                          if None (about 2 us of host time). See "Host cost and caller buffers" below.
      zero_inactive_out   True: the output rows of tokens t >= valid_len and of padding requests are stored as +0 on
                          every path. False (default): their contents are unspecified. The separate path stores +0;
                          the fused kernel skips those stores.
      fused               None (default): the dispatch's choice (dispatch.py select_kernels, memoized per call
                          shape). Per architecture (sm_100 / sm_103) and T it runs the fused conv + GDP kernel (one
                          kernel per step) or the separate conv -> GDP pair by B * H items, with per-(T, H) entries
                          for the tuned H (10, 20, 40, 80) and the nearest tuned H for other head counts. False:
                          always the separate pair. True: always the fused kernel. An FP32 state always runs the
                          separate pair; fused=True raises NotImplementedError.
      silu                the SiLU form. It is the caller's numerics choice, not a tuning knob. "tanh" (default):
                          z (0.5 + 0.5 tanh(z / 2)) with one tanh.approx.f32 (conv_math.silu_pair). It is within about
                          1 FP16 ulp of exact SiLU on the layer's input range, has a larger relative error only in the
                          far negative tail where |SiLU| is tiny, and is exactly 0 for z <= -16. "ex2rcp": exact SiLU,
                          z rcp(1 + ex2(-z log2 e)). Every kernel computes the form passed here, and the dispatch
                          does not depend on it.
      pdl                 launch with programmatic dependent launch. Each kernel executes griddepcontrol.wait before
                          it reads its predecessor's outputs. Only the separate conv triggers its dependents
                          (griddepcontrol.launch_dependents at entry), which lets the GDP load the metadata, checkpoint
                          and history rings while the conv runs. The GDP and fused kernels do not trigger, so the
                          kernel after them starts when they finish. Launch in_proj and the op back to back on one
                          stream: the op's first kernel always waits, so pdl=True is safe after any producer and is
                          not a tuning knob, and its pre-wait prologue (metadata, history and conv-tap loads) runs
                          under the GEMM's tail. How much it overlaps depends on when the GEMM triggers its
                          dependents: cuBLAS BF16 (nvjet) triggers early, FlashInfer's CuTe-DSL mm_fp4 at CTA end, and
                          cuBLASLt NVFP4 (CUTLASS 3.x kernels) not at all, so the op then starts when the GEMM
                          finishes.
      ring_layout         "banked" (default) or "canonical" (the table above). One layout per process: the rings a
                          step writes are read by the next step's kernels, so a second layout in the same process
                          raises ValueError. Both layouts run the same arithmetic: out, the checkpoint, the conv state
                          and every ring value are byte-identical; only the slots differ. banked never wraps a history,
                          which measured faster on B200, and costs ring memory: R = 2 (8 + T) instead of 8 + 2T. At T8
                          that is +33 % K / U / g ring bytes (+21 % of FP16 checkpoint + rings per head); at T1 +80 %
                          (+33 %). The dispatch tables differ by layout only at B200 T8: canonical is supported and
                          correct but tuned only there; at T < 8 on B200 and on all of B300 it runs the banked-tuned
                          plans. Integrators who want canonical (e.g. for capacity) should tell us, and we will do a
                          canonical tuning pass.
      ring_bank           banked: int32 [B], required, contiguous, on x's device. Request r's bank k in {0, 1}, kept
                          per request with base and hist_len and flipped by the caller on a flush step (step 6). A new
                          request may use either bank. A canonical ring (hist_len = P, base b) converts to banked slots
                          by S k + t <- (b + t) mod R for t < P and a chosen k. canonical: must be None.
      null_block_id       int >= -1 (default -1), as FlashInfer's gdn_decode null_block_id: rows whose state_indices
                          value is <= null_block_id are padding. -1: the negative values. 0: also 0, so vLLM passes
                          its block ids, padded with NULL_BLOCK_ID = 0, unchanged; the op then never reads or writes
                          pool slot 0 for a padding row. A compile-time constant (one build per value). Every value
                          compiles the same instructions (only the live-slot constant differs) and measured the same
                          time as the default, so passing null_block_id=0 costs nothing against remapping the padding
                          rows to -1; both work.
      workspace           optional uint8 [>= workspace_bytes(T, B, H)], contiguous, 16-B aligned, on x's device: the
                          separate pair's intermediates (Q, V and gate values between the conv and the GDP; about
                          656 B per (request, head, token)). None (default): the op allocates them per call (about
                          1.5 us). Contents are scratch: the step overwrites them and leaves nothing for the caller,
                          and the workspace is in use from the call until the GDP kernel finishes on the stream, so
                          calls that may run concurrently (different streams, or graphs replayed concurrently) need
                          their own; calls on one stream may share one. It must not overlap any other argument. The
                          fused kernel uses none, but any given workspace is checked the same way.
      gated_norm          None (default), or (z, weight, eps): out holds the gated RMSNorm of the GDP output instead
                          of the output: per (token, head), over the head's 64 BF16 outputs x, y = silu(z) x, out =
                          RN_bf16(y / sqrt(mean(y^2) + eps) weight), the gate applied before the norm (vLLM's
                          RMSNormGated(norm_before_gate=False) as Nemotron-4's GDP layer builds it, and TRT-LLM's
                          gated_rmsnorm_heads; the op replaces those norm calls after it; gated_rmsnorm gives the
                          same bytes for rows outside the op, e.g. after prefill). The norm group is the 64-wide head:
                          group_size = value_dim / num_groups with num_groups == num_heads, as every Nemotron-4 GDP
                          layer has (vLLM's nemotron4.py refuses gdp_num_groups != gdp_num_heads); grouped GDP heads
                          are not supported. z: the gate, BF16 [B*T,
                          64*H], unit column stride, 16-B aligned base and row stride (the in_proj output's leading 64*H
                          columns: proj[:, :64*H]); weight: BF16 [64*H], contiguous, 16-B aligned; eps: a float >= 0
                          (compiled in). Rows the op leaves unspecified or +0 stay so. Numerics: one FP32 arithmetic in
                          every placement (gated_norm.py: silu by div.full and a fast exp, butterfly sum, rsqrt.approx),
                          so the placements write the same bytes; against the op without gated_norm followed by
                          TRT-LLM's gated_rmsnorm_heads, vLLM's Triton or FLA kernel or its Inductor-compiled
                          forward_native: <= 1 BF16 ulp on few elements (another operation order).
                          Placement: the call runs the norm-off plan (family, fused knob set, separate row), with the
                          norm placed per dispatch.GATED_NORM_TABLE (per T, H and item count; the table may also
                          override the family and change fused knobs / separate options there): an epilogue
                          implementation of the GDP / fused kernel
                          (gated_norm.EPILOGUE_IMPLS), or a standalone kernel (gated_norm.GatedNormKernel) launched
                          after the op's kernels in the same host call (their PDL dependent with pdl); every placement
                          gives the same bytes. z and weight are checked
                          like the op's other tensors on every call (the cached launch's compiled checks).
      launch_dependents   with pdl: the op's last kernel (the fused kernel, the GDP, or the standalone gated norm)
                          executes griddepcontrol.launch_dependents early (GDP / fused: from the launch's last wave;
                          norm: after its loads), so a next kernel launched with PDL (e.g. out_proj) starts its
                          pre-wait prologue while the op finishes. The dependent's griddepcontrol.wait still waits for
                          the op's full completion and memory flush, so out is safe to read after it. A kernel launched
                          without PDL is unaffected. False (default): the kernels as without the option (the GDP still
                          releases the standalone gated norm, its own PDL dependent). Compiled in. Recommended when
                          out_proj (or its activation quant) is launched with PDL: 0.9-1.6 us per layer measured on
                          B200 with an NVFP4 out_proj, most of the layer's gain at low batch.
      gated_norm_placement  advanced, for testing and tuning: None (default) takes the dispatch's placement; one of
                          gated_norm.PLACEMENTS ("epilogue", "shared_row", "standalone") forces it (same bytes, other
                          speed). Requires gated_norm.

    Returns `out`, BF16 [B, T, H, 64]. Rows of tokens t >= valid_len and of padding requests are +0 with
    zero_inactive_out=True and unspecified otherwise; by default the caller reads only rows t < valid_len of active
    requests.

    Numerics: the conv and norms run in FP32 with one rounding per stored value (K / Q ring and buffers FP16, U FP16,
    out BF16). The solve uses FP16 tensor-core MMAs with FP32 accumulation. An FP16 checkpoint's fold is rounded
    stochastically by default. Against an FP64 reference that rounds at the same storage points, the largest errors
    (test_gdp_conv_replay.py) are about 4.3e-3 of max |out| and 1e-3 of max |U|. The fused kernel stores the
    same bytes as the separate path where the separate conv runs 8 channels per thread. At small item counts the
    separate conv runs 4 channels per thread and sums its K / Q norms in another order, which gives 1-ulp differences
    in some K / Q values. The fused kernel's register conv (knob mw_conv_engine="regs") runs 4 channels per lane and
    matches the 4-channel bytes.

    State dtypes (state.dtype; one compile per dtype; the rings and every other input are the same for all three):
      FP16   the checkpoint is R's FP16 MMA operand as stored. The flush fold runs in FP32 from it and rounds to FP16
             (round to nearest or stochastic).
      BF16   runs on the separate pair and the fused kernel, same dispatch. R = S [K; Q]^T is an FP16 MMA and there
             is no BF16 x FP16 MMA, so the GDP converts the loaded checkpoint to FP16 in shared memory. This is exact
             for 2^-14 <= |s| < 65504, the range an FP16 checkpoint must stay in anyway; the stored BF16 value is
             never affected. The flush fold is the FP16 one, rounded once to BF16 (round to nearest, or stochastic
             with all 32 seed bits). One BF16 rounding is up to 2^-8 relative, 8x FP16's 2^-11, so a BF16 checkpoint
             is less precise than an FP16 one whenever the values fit FP16 (test_bf16_state.py). It is also
             slower than FP16: the conversion sits between the checkpoint load and R, and the flush stores come from
             registers instead of a TMA store.
      FP32   correctness-first, separate pair only (fused=True raises NotImplementedError). The checkpoint stays in
             global memory as FP32 and is narrowed to FP16 only as R's MMA operand. The flush fold accumulates in
             FP32 and stores FP32: no state rounding, seed ignored. Its history products enter the tensor-core fold
             as an FP16 hi / lo pair, so one fold is within about 5e-7 of max |state| of the FP64 fold. Over long
             chains the FP32 checkpoint stays closer to an FP64 chain than the FP16 one does
             (test_fp32_state.py); the FP16 U ring and solve operands remain. Cost: about 2x the FP16 state's
             conv + GDP time (twice the checkpoint bytes, moved by the math warps instead of TMA). Not tuned.

    Draft length: T is compiled in, and x always has T rows per request, so in_proj and the conv run on T rows. A
    request with valid_len < T (a short draft) costs somewhat less than a full one. Still compile the smallest T that
    covers the step's drafts: padding shorter drafts to a larger T build measured slower than the native build.

    New requests (prefill handoff): all-zero metadata means "fresh after prefill". The op does no prefill. When a
    request enters decode after its prompt (L tokens) was prefilled elsewhere, its first step needs:
      - base = 0, hist_len = 0, and banked ring_bank = 0. vLLM and TRT-LLM zero their per-slot trackers on slot
        allocation, prefill and disaggregated arrival.
      - rows 0, 1, 2 of its conv-state line = the conv inputs (the in_proj conv channels, in the x channel order
        above) of prompt tokens L - 3, L - 2, L - 1, oldest first, and 0 for positions before the prompt (L < 3).
        This is what vLLM's prefill causal_conv1d_fn and TRT-LLM's prefill write into a token-major conv state. The
        step's conv then reads rows 0..2 and then x_0, as vLLM's causal_conv1d_update does on its first decode step,
        and writes x_t to row (3 + t) mod R_c. A reused line needs only rows 0..2 written; its other rows are
        overwritten before they are read.
      - state[slot] = the recurrent state after the prompt in the state's dtype, V x K ([H, 64, 128]).
      - the K / U / g ring slots need no initialization: with hist_len = 0 nothing is read from them.
    In general, with hist_len = 0 and any base b in [0, M), rows (b + i) mod R_c, i = 0..2, hold the 3 taps. After the
    first step base, hist_len and ring_bank follow the flush rule above, and the conv-state line needs no further
    caller writes.

    Ring sizes and T: the slot layout does not depend on T, and M depends only on the allocations, so a request may
    switch T between steps on the same rings if they fit the largest T used: R >= ring_slots(T_max) and
    R_c >= T_max + 2.

    Validation: the host checks (shapes, dtypes, strides and layouts, 16-B alignment of the pool slots, metadata,
    seed, ring_bank, ab and out, x on the current CUDA device, compute capability, flush_min, R >= ring_slots(T,
    ring_layout), R_c >= T + 2) are the same on every path and run before the first kernel launch. A call that fails
    them raises ValueError and changes nothing; it also does not claim the process's ring layout. A call of an
    already validated form runs fewer host checks but rejects the same calls (see "Host cost and caller buffers").
    Device-resident metadata values are not checked, since that would need a device sync: state_indices and
    conv_state_indices must be < pool / lines, 0 <= base < M, 0 <= hist_len <= min(16, R - T) (banked: <= S) and
    hist_len < flush_min + T_max, ring_bank in {0, 1}, and 1 <= valid_len <= T on active rows. Out-of-range values are
    undefined behaviour (out-of-bounds accesses or wrong results).

    Pool and batch size: unbounded apart from device memory. The kernels switch their large offsets to 64 bits per
    shape when a tensor spans 2^31 or more elements; the remaining 32-bit offsets cannot overflow below about 1 TB of
    inputs. Tested past 2^32 elements.

    Measured scope: the dispatch tables are timed on 148-SM B200 (sm_100a) and B300 (sm_103a) GPUs at H = 80, 40, 20
    and 10. Other head counts run with the nearest tuned H's tables (dispatch.py tuned_heads), untimed.

    Launch: one conv kernel and one GDP kernel (one compiled host function launches both, pair.py), or the fused
    kernel, on the current torch stream of x's device. Kernels compile on first use per shape and option set and are
    cached, so run a warmup before CUDA graph capture. The calls are graph-capturable.

    Host cost and caller buffers. The first call of a form (options, shapes, strides, dtypes, device) takes the full
    path: every host check above, the dispatch and the compile-cache lookup (about 120 us fused / 210 us separate on a
    B200, plus compilation on first use). Later calls of that form reuse its launch (op._Launcher). They check in Python
    only what can differ between such calls (current device, ab inside x's allocation, metadata dtypes, the ring-layout
    claim). The kernels' compiled TVM-FFI wrappers then check every tensor's dtype, shape, strides, alignment and
    device before anything launches. A call that fails these checks falls back to the full path, which raises its
    ValueError or validates the new form. Eager host time per call on a B200: fused about 11 us (9 with a caller
    out); separate pair about 15 us (12 with a caller out and workspace). A replayed CUDA graph runs none of this.
    GDP_NC_VALIDATE=1 (read at import) sends every call through the full path. It is a debugging aid: without it no
    check that guards memory or results is skipped.
    out and workspace are optional. Long-lived buffers reused across calls save the per-call allocations (out about
    2 us, workspace about 1.5 us) of eager calls; buffers the caller allocates per call save nothing, since the op
    allocates from the same torch caching allocator. A graph replays its captured allocations at no host cost.
    - Sizing: out as above; workspace_bytes(T, B, H) for the workspace (about 656 B per request, head and token). A
      larger buffer, or one sized for the largest T / B used, also works.
    - Lifetime and streams: the kernels write out, and use the workspace as scratch, asynchronously on the current
      stream until they finish. Keep both alive, and do not read out or touch the workspace from another stream,
      until then. Calls in stream order may share one workspace. Calls that may run concurrently (other streams, or
      graphs replayed concurrently) each need their own.
    - CUDA graphs: a graph captures the buffer addresses. Keep a captured out / workspace alive and unmoved for the
      graph's lifetime, and do not share one workspace between graphs that may replay concurrently.
    """
    try:
        route = _route_key(x, gate_params, state, k_ring, conv_state, state_indices, flush_min, stochastic_rounding,
                           out, zero_inactive_out, fused, silu, pdl, ring_layout, ring_bank, null_block_id, workspace,
                           gated_norm, gated_norm_placement, launch_dependents)
        hash(route)
    except Exception:       # noqa: BLE001 (not tensors / malformed or unhashable options: the full path raises)
        route = None
    launcher = None if VALIDATE else _LAUNCHERS.get(route)
    if launcher is not None:
        result = launcher.launch(x, ab, conv_weight, conv_state, conv_state_indices, gate_params, state, k_ring, u_ring,
                                 g_ring, state_indices, base, hist_len, valid_len, seed, scale, flush_min, out,
                                 ring_layout, ring_bank, workspace, gated_norm)
        if result is not None:
            return result
    # The full path: every host check, the dispatch, the compile-cache lookup (and the compile of a new form).
    batch_size = state_indices.shape[0]
    heads = gate_params.shape[-1]
    if batch_size == 0:
        raise ValueError("empty batch")
    if x.dim() != 2 or x.shape[0] % batch_size:
        raise ValueError("x must be [B*T, >= 704*H]")
    tokens = x.shape[0] // batch_size
    if not 1 <= tokens <= 8:
        raise ValueError("T must be 1..8 (x has B*T rows)")
    # Odd H, ahead of check_conv_inputs' generic alignment message: the unpadded in_proj row is 8-B misaligned.
    if heads % 2 and (x.stride(0) * x.element_size()) % 16:
        raise ValueError(f"H = {heads} GDP heads per rank is odd: H per rank must be even. The in_proj row of 772*H "
                         "BF16 values is not 16-B aligned for an odd H, and the fused kernel's TMA loads of x need a "
                         "16-B row stride. Workaround: pad the in_proj output row to 772*H + 4 values (four zero "
                         "weight rows appended to in_proj, or a GEMM output buffer with a padded row stride; x and ab "
                         "keep the same slices); see the integration notes (COMMON.md, odd H per rank).")
    if silu not in SILU_MODES:
        raise ValueError(f"silu: one of {SILU_MODES}")
    if tuple(gate_params.shape) != (2, heads) or gate_params.dtype != torch.float32 or not gate_params.is_contiguous():
        raise ValueError("gate_params must be contiguous FP32 [2, H] = (A_log; dt_bias)")
    if ab.dim() != 2 or tuple(ab.shape) != (batch_size * tokens, (NU + 1) * heads) or ab.dtype != torch.bfloat16 \
            or ab.stride(1) != 1 or ab.stride(0) != x.stride(0):
        raise ValueError("ab must be a BF16 [B*T, 4*H] view of the in_proj rows of x (same row stride)")
    # Same allocation first: pointer arithmetic alone can pass for an unrelated buffer that happens to sit after x.
    if ab.device != x.device or ab.untyped_storage().data_ptr() != x.untyped_storage().data_ptr():
        raise ValueError("ab must be a view of the same in_proj allocation as x")
    ab_offset = (ab.data_ptr() - x.data_ptr()) // x.element_size()
    if ab_offset < C_HEAD * heads or (ab.data_ptr() - x.data_ptr()) % x.element_size():
        raise ValueError("ab must lie in x's in_proj rows after the 704*H conv channels")
    ring_layout = _ring_layout(ring_layout)
    banked = ring_layout == "banked"
    ring = k_ring.shape[2] if k_ring.dim() == 5 else 0
    if ring < ring_slots(tokens, ring_layout) or (banked and ring % 2):
        raise ValueError(f"k_ring / u_ring / g_ring: R = {ring} slots, need R >= ring_slots(T={tokens}, "
                         f"{ring_layout!r}) = {ring_slots(tokens, ring_layout)}"
                         + (" and even (two banks of R / 2)" if banked else ""))
    if conv_state.dim() != 3 or conv_state.shape[1] < tokens + 2:
        raise ValueError(f"conv_state: R_c rows >= T + 2 = {tokens + 2} needed")
    if banked:
        if ring_bank is None or ring_bank.dtype != torch.int32 or tuple(ring_bank.shape) != (batch_size,) \
                or not ring_bank.is_contiguous() or ring_bank.device != x.device:
            raise ValueError("ring_layout='banked': ring_bank must be a contiguous int32 [B] tensor on x's device")
    elif ring_bank is not None:
        raise ValueError("ring_bank is for ring_layout='banked' only")
    # canonical: base < lcm(R, R_c); the kernels reduce it mod R (compile-time, only when R_c does not divide R)
    modulus = None if banked else base_modulus(ring, conv_state.shape[1], "canonical")
    if fused not in (None, False, True):
        raise ValueError("fused: None, False or True")
    if isinstance(null_block_id, bool) or not isinstance(null_block_id, int) or null_block_id < -1:
        raise ValueError("null_block_id: an int >= -1")
    if state.dtype == torch.float32:
        if fused:
            raise NotImplementedError(f"fused={fused!r}: a float32 state runs the separate conv -> GDP pair only "
                                      "(fused=None or False)")
        fused = False
    if out is None:
        out = torch.empty((batch_size, tokens, heads, DV), dtype=torch.bfloat16, device=x.device)
    fresh_u = _unused_fresh_u(batch_size, tokens, heads, x.device)
    need = workspace_layout(batch_size, tokens, heads)[1]
    if workspace is not None and not _workspace_ok(workspace, need, x.device):
        raise ValueError(f"workspace must be a contiguous 16-B aligned uint8 tensor of >= workspace_bytes(T, B, H) = "
                         f"{need} bytes on x's device")
    _check_call(x, ab, conv_weight, conv_state, conv_state_indices, state, state_indices, out, fresh_u, k_ring,
                u_ring, g_ring, hist_len, base, valid_len, seed, ring_bank, flush_min=flush_min, tokens=tokens,
                heads=heads)
    norm = ()
    if gated_norm is not None:
        norm, eps = check_gated_norm(gated_norm, batch_size * tokens, heads, x.device)
        gated_norm = (norm[0], norm[1], eps)
    if gated_norm_placement is not None and (gated_norm is None or gated_norm_placement not in PLACEMENTS):
        raise ValueError(f"gated_norm_placement: None or one of {PLACEMENTS}, with gated_norm")
    if not isinstance(launch_dependents, bool):
        raise ValueError("launch_dependents: a bool")
    # Every host check has passed: nothing below raises ValueError, so an invalid call never claims a layout.
    _claim_ring_layout(ring_layout)
    # silu is the caller's: the plan depends on T, B, H and the layout only, and every kernel runs the given form.
    launch_plan = select_kernels(tokens, batch_size, heads, x.device, fused=fused, ring_layout=ring_layout,
                                 gated_norm=None if gated_norm is None else gated_norm_placement or True)
    placement = launch_plan.gated_norm
    norm_args = {}
    if placement is not None:
        norm_args = dict(gated_norm=gated_norm) if placement == "standalone" else dict(
            gated_norm=gated_norm, gated_norm_impl=placement)
    # Canonical launches take no banked arguments, which keeps their compile keys free of the banked options.
    banked_args = dict(ring_layout=ring_layout, ring_bank=ring_bank) if banked else {}
    # Likewise null_block_id: passed (and in the compile keys) only when it is not the default -1.
    null_args = dict(null_block_id=null_block_id) if null_block_id != -1 else {}
    # Launchers are kept only for calls whose options are plain Python values (a NumPy scalar or 0-d tensor option goes
    # through the full path every call): their route key then equals exactly the calls the full path treats alike.
    cacheable = route is not None and all(type(v) in _PLAIN for v in route[8:])
    metadata_words = (conv_state_indices, state_indices, base, hist_len, valid_len, seed) + (
        () if ring_bank is None else (ring_bank,))
    launcher = _Launcher()
    launcher.select = select_kernels
    launcher.fused = launch_plan.fused
    launcher.fresh_u = fresh_u
    launcher.out_shape = tuple(out.shape)
    launcher.int_dtypes = tuple(t.dtype for t in metadata_words)
    if launch_plan.fused:
        fn, tensors = prepare_fused(
            x, conv_weight, conv_state, conv_state_indices, state, state_indices, out, fresh_u, k_ring, u_ring, g_ring,
            hist_len, base, valid_len, seed, gates=(ab, gate_params), flush_min=flush_min,
            stochastic_rounding=stochastic_rounding, write_fresh_u=False, pdl=pdl, zero_inactive_out=zero_inactive_out,
            knobs=dict(launch_plan.knobs), base_modulus=modulus, silu=silu, **banked_args, **null_args, **norm_args,
            **(dict(gated_norm_placement="standalone") if placement == "standalone" else {}),
            launch_dependents=launch_dependents)
        fn(*tensors, float(scale), int(flush_min), *norm)
        launcher.fn, launcher.caches, launcher.ab_min = fn, _fused._COMPILED, 2 * C_HEAD * heads
        launcher.workspace_bytes = need
        launcher.last = (dict(_fused.LAST_LAUNCH),)
        if cacheable:
            _LAUNCHERS[route] = launcher
        return out
    # The separate pair: the conv's and the GDP's checks and kernels (prepare_*), one compiled host function launching
    # both (pair.SeparatePair) with the intermediates in the workspace.
    ws = (torch.empty(need, dtype=torch.uint8, device=x.device) if workspace is None else workspace[:need])
    q_buf, v_buf, log_alpha, beta = _workspace_views(ws, batch_size, tokens, heads)
    bank = ring_bank if banked else base        # the kernels' bank words: canonical base (never read), banked ring_bank
    conv_key, conv_kernel, conv_args = prepare_conv(
        x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices, base, hist_len, valid_len,
        scale=scale, tokens=tokens, pdl_wait=pdl, trigger="entry" if pdl else "none", a_log=gate_params[0],
        dt_bias=gate_params[1], log_alpha=log_alpha, beta=beta, ab_offset=ab_offset, silu=silu, **launch_plan.conv,
        **(dict(banked_args, flush_min=flush_min) if banked else {}), **null_args, kernel_only=True)
    gdp_key, gdp_kernel, _ = prepare_gdp(
        q_buf.permute(0, 2, 1, 3), v_buf.view(batch_size, heads, tokens, NU, DV).permute(0, 2, 1, 3, 4), log_alpha,
        beta, state, state_indices, out, fresh_u, k_ring, u_ring, g_ring, hist_len, bank, valid_len, seed,
        flush_min=flush_min, stochastic_rounding=stochastic_rounding, write_fresh_u=False, pdl=pdl,
        base_modulus=modulus, **launch_plan.gdp, **null_args, **(dict(ring_layout=ring_layout) if banked else {}),
        **(norm_args if placement not in (None, "standalone") else {}),
        launch_dependents=launch_dependents or placement == "standalone", kernel_only=True)
    vec_shape = heads % 2 == 0 and ab_offset % 2 == 0
    gate_vec = vec_shape and gate_params.data_ptr() % 8 == 0          # prepare_conv's gate_prep_vec
    tensors = (x, ab, conv_weight, conv_state, k_ring, state_indices, conv_state_indices, base, hist_len, valid_len,
               bank, gate_params, ws, state, out, fresh_u, u_ring, g_ring, seed)
    norm_key = norm_kernel = None
    if placement == "standalone":
        norm_key, norm_kernel = standalone_kernel(tokens, heads, gated_norm[2], null_block_id, pdl, launch_dependents,
                                                  batch_size * tokens * heads)
    fn = prepare_pair(conv_key, conv_kernel, gdp_key, gdp_kernel, tensors, batch_size, tokens, heads, gate_vec,
                      compile_arch(torch.cuda.get_device_capability(x.device)), norm, norm_key, norm_kernel)
    ints = (*conv_args[13:18], conv_args[22])       # B * H, H, x pitch, lookahead, ab_offset, gate-prep CTAs
    fn(*tensors, float(scale), *ints, int(flush_min), *norm)
    launcher.fn, launcher.caches, launcher.ints = fn, _pair._COMPILED, ints
    launcher.ab_diff = ab_offset * x.element_size()
    launcher.vec_shape, launcher.gate_vec, launcher.workspace_bytes = vec_shape, gate_vec, need
    launcher.last = (dict(_conv.LAST_LAUNCH), dict(_gdp.LAST_LAUNCH))
    if cacheable:
        _LAUNCHERS[route] = launcher
    return out
