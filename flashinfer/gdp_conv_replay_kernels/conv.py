# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ring-aware conv: the separate conv kernel in front of the replay GDP (gdp.py).

What one call does, for every (request r, head h) item (one CTA per item):
  * the causal conv of vLLM's spec-decode causal_conv1d_update with width 4, no bias, SiLU on every conv channel (V, K
    and Q): z_t = sum_j w[c, j] * seq[t + j][c] over seq = [3 conv-state taps, x_0 .. x_{T-1}], y_t = SiLU(z_t), in
    FP32;
  * K (3 rows of 128 per token): y / sqrt(sum(y^2) + 1e-6) in FP32 -> K ring slot (base + P + t) mod R (banked: the
    request's bank);
  * Q (one row of 128): scale * y / sqrt(sum(y^2) + 1e-6) -> per-step Q buffer [B, H, T, 128];
  * V (3 x 64): y -> per-step V buffer [B, H, T, 192];
  * the conv-state update (raw BF16 bits): rows (pos + t) mod R_c <- x_t, t < n;
  * the gate prep: the spare CTAs compute the head's log_alpha [B, T, H] and beta [B, T, H, 3] (FP32) from the raw
    in_proj a / b logits, with the fixed roundings of _ptx.py "gate math".
Every stored value is rounded once (RN) from FP32. Tokens t >= valid_len are computed on in-bounds rows of the padded
x allocation but never stored; padding rows (state_indices <= null_block_id, default -1) and valid_len == 0 rows are
not touched.

Conv-state position: the row of token position q is q mod R_c (R_c >= T + 2). The position of x_0 is base + hist_len +
CONV_POS_OFFSET (3), where base is the replay ring's cursor (any base >= 0). The kernel reduces it mod R_c, and the K
slot base + hist_len mod R, with constant moduli, so R_c need not divide R. All-zero metadata reads its taps from rows
0..2 (gdp_conv_replay's "fresh after prefill"). In the kernel the row is (base + hist_len) mod R_c, then + 3 by one
conditional subtract.

Numerics: conv_math.py (fma.rn.f32.bf16 conv, SiLU = silu_pair(silu), packed-FMA sum of squares, butterfly, rsqrt).
The norm sees the FP32 SiLU output (no BF16 rounding of y first), unlike vLLM's l2norm on its BF16-stored conv output.

Physical layouts (row-major, 16-B aligned):
  x            [B*T, pitch] BF16 view of the in_proj output starting at the V channel block; channel blocks in the
               checkpoint's householder-major order V [3, H, 64] | K [3, H, 128] | Q [H, 128] (704*H conv channels;
               conv_math.v_run / k_run / q_run); token (r, t) is row r*T + t
  conv_weight  [704*H, 4] BF16, same channel order, w[c, 0] multiplies the oldest tap
  conv_state   [lines, R_c, 704*H] BF16 (channel-contiguous rows); line = conv_state_indices[r]; each line dense, any
               16-B multiple line stride (compiled in when not dense: line_stride)
  q_buf        [B, H, T, 128];  v_buf [B, H, T, 192];  k_ring [pool, H, R, 3, 128]   (FP16; k_ring: each slot
               dense, any 16-B multiple slot stride, compiled in when not dense: k_slot_stride)
  metadata     int32 [B]: state_indices (K-ring pool slot; <= null_block_id = padding row), conv_state_indices
               (conv-state line), base, hist_len (P), valid_len (n); bank_words (banked: ring_bank; canonical: unread)

Thread map (`vec` channels per thread, 2 BF16 per 32-bit word):
  threads [0, 4*128/vec): the four 128-channel rows Q, K u0, K u1, K u2 (128/vec lanes each, warp-aligned, so a row's
  sum of squares is a log2(128/vec)-step butterfly); then 192/vec V lanes; the remaining lanes of the last warp
  (8 for vec 8, 16 for vec 4) issue the L2 prefetch. vec 8: 96 threads, 16-B vectors; vec 4: 192 threads, 8-B vectors.
Tokens are computed in groups of `group` independent chains, so the MUFU and shuffle latencies of two tokens overlap.

Compile-time options (none changes an output value):
  trigger      "entry" (see PDL below) or "none".
  vec, group, min_blocks   channels per thread (4 | 8), tokens per independent chain group, and the CTAs-per-SM hint.
  ring_layout, flush_min   "canonical" or "banked" K ring (gdp_stages.GdpStages.ring_layout); flush_min is compiled in
               for banked.
  line_stride, k_slot_stride   pool slot strides of conv_state / k_ring, compiled in when the tensor is not dense.
  stage        "regs": x rows and taps are loaded into registers; "smem": they land in SMEM by cp.async and each token
               group reads its window back.
  l2so         L2 store policy: outputs evict_last, conv-state rows evict_first (see l2state).
  l2state      "first": with l2so, the conv-state stores carry evict_first; "normal": no hint on them.
  taps_early   the conv-state tap loads are issued before the PDL wait (they are not a predecessor's output).
  shape        (H, x row pitch) as compile-time constants instead of kernel arguments.
  diet         code-size options (DIET_OPTIONS below); same values as the plain path.
  silu         "ex2rcp" (this kernel's default) or "tanh" (gdp_conv_replay's default): conv_math.silu_pair.
  taps_ef      plain regs path (stage "regs", no diet, taps not early): the conv-state tap loads carry an L2 evict_first
               policy.
  gate_prep_vec   the gate prep uses vector loads and stores (set by run_conv when H, ab_offset and the A_log /
               dt_bias alignment allow it); without it, the scalar form loads every input of the thread's heads before
               any math or store. Both forms: GATE_PREP_HEADS = 2 heads per thread.

L2 prefetch (`lookahead` > 0): the spare lanes bulk-prefetch the x rows and conv-state tap rows of item
`item + lookahead`; one CTA lifetime later that item's loads hit L2. No data is consumed from it.

PDL: `pdl_wait` executes griddepcontrol.wait after the metadata and weight loads and before the first x load.
`trigger="entry"` executes griddepcontrol.launch_dependents first thing, so a PDL-launched GDP can run its pre-wait
work while the conv runs. The dependent must griddepcontrol.wait before reading q_buf / k_ring / v_buf.

Host policy (resolve_config; thresholds in items = B * H, SMALL_ITEMS and PREFETCH_MIN_ITEMS below): up to 640 items
vec 4; up to 4096 items vec 8; above, vec 8 with the L2 prefetch 2 x #SM CTAs ahead. The dispatch can override vec,
group, lookahead and min_blocks.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream, make_ptr
import cutlass.utils as utils

from ._umma import U
from ._ptx import (l2_policy, load_hint, log_alpha_of, log_alpha_bf16_half, prefetch_l2, sigmoid_of,
                   sigmoid_bf16_half)
from .conv_math import (C_HEAD, CONV_POS_OFFSET, DK, DV, NU, SILU_MODES, WIDTH, butterfly_sums, conv_silu, k_run,
                        l2norm_scale, q_run, sum_squares, v_run)
from .host import check_conv_inputs, compile_arch, compile_ffi, is_slot_dense, slot_stride
from .ops import gload, gstore, gstore_l2_hint, gmem_scalar, sel, sload, stage_g2s

_DT = {torch.float16: Float16}


def _runs(head_idx, heads):
    """The seven channel runs of one head in one token row (3 V runs, 3 K runs, Q): (element offset, bytes)."""
    return tuple((Int64(v_run(head_idx, u, heads)), DV * 2) for u in range(NU)) \
        + tuple((Int64(k_run(head_idx, u, heads)), DK * 2) for u in range(NU)) \
        + ((Int64(q_run(head_idx, heads)), DK * 2),)


# ---------------------------------------------------------------------------------------------------- kernel
class RingConvKernel:
    """The separate conv kernel (module docstring). Build and launch it through run_conv."""

    @property
    def live_min(self):
        """The smallest live slot, null_block_id + 1 (a compile-time int): a row is live iff state_indices >= it."""
        return self.null_block_id + 1

    def __init__(self, tokens, ring_slots, pdl_wait=True, trigger="entry", vec=8, group=2, min_blocks=None,
                 conv_rows=None, l2so=False, gate_prep_vec=True, stage="regs", l2state="first",
                 taps_early=False, shape=None, diet=(), silu="ex2rcp", ring_layout="canonical", flush_min=9,
                 taps_ef=False, line_stride=None, k_slot_stride=None, null_block_id=-1):
        if trigger not in ("none", "entry"):
            raise ValueError("trigger must be none | entry")
        if vec not in (4, 8):
            raise ValueError("vec must be 4 or 8")
        self.tokens, self.ring_slots = tokens, ring_slots
        # conv-state ring rows R_c >= T + 2
        self.conv_rows = tokens + WIDTH - 2 if conv_rows is None else conv_rows
        self.l2so = l2so
        if self.conv_rows < tokens + WIDTH - 2:
            raise ValueError("conv-state rows: T + 2 or more")
        self.pdl_wait, self.trigger, self.min_blocks = pdl_wait, trigger, min_blocks
        self.vec, self.words_per_thread = vec, vec // 2  # channels / 32-bit words per thread per row
        self.lanes_per_row = DK // vec                   # lanes per 128-channel row: 16 | 32
        self.norm_threads = 4 * self.lanes_per_row       # Q, K u0, K u1, K u2: 64 | 128
        self.v_threads = NU * DV // vec                  # 24 | 48
        self.threads = self.norm_threads + 32 * ((self.v_threads + 31) // 32)   # 96 | 192
        self.first_prefetch_lane = self.norm_threads + self.v_threads           # spare lanes: 88 | 176
        self.gate_prep_vec = gate_prep_vec
        self.gate_prep_heads = GATE_PREP_HEADS
        if l2state not in ("first", "normal"):
            raise ValueError("l2state: first | normal")
        self.l2state = l2state
        self.taps_early = taps_early
        self.taps_ef = taps_ef
        # ring_layout "banked" (gdp_stages.GdpStages.ring_layout): the K window goes to slot S (bank ^ flush) +
        # (flush ? 0 : P) + t, S = R / 2, flush = P >= flush_min (compile-time); the bank word of request r is read
        # through the `bank_words` pointer (canonical: that pointer is never read).
        if ring_layout not in ("canonical", "banked"):
            raise ValueError("ring_layout: canonical | banked")
        if ring_layout == "banked" and ring_slots % 2:
            raise ValueError("ring_layout banked: R = 2 S")
        self.banked = ring_layout == "banked"
        self.flush_min = flush_min
        self.shape = shape                               # (H, x pitch) compile-time, or None
        # Pool slot strides (elements, compile-time; host.slot_stride): conv_state's line stride and k_ring's slot
        # stride, or None for a dense tensor (dense address math: R_c * 704 H / H * R * 384).
        self.line_stride, self.k_slot_stride = line_stride, k_slot_stride
        # Padding rows: state_indices <= null_block_id (compile-time int >= -1; live tests slot >= live_min).
        if int(null_block_id) < -1:
            raise ValueError("null_block_id: >= -1")
        self.null_block_id = int(null_block_id)
        self.diet = frozenset(diet)
        unknown = self.diet - DIET_OPTIONS
        if unknown:
            raise ValueError(f"diet: unknown {sorted(unknown)}")
        # The diet path is compiled when any diet option is given ("hoist" alone = the hoisted path); otherwise the
        # plain path runs (same values).
        self.diet_path = bool(self.diet)
        if silu not in SILU_MODES:
            raise ValueError(f"silu: one of {SILU_MODES}")
        self.silu = silu
        if stage not in ("regs", "smem"):
            raise ValueError("stage: regs | smem")
        self.stage = stage
        self.row_words = C_HEAD * 2 // 4                # one token row of a head (704 BF16 channels) in 32-bit words
        self.smem_bytes = (WIDTH - 1 + tokens) * self.row_words * 4 if stage == "smem" else 0
        self.shfl_offsets = [self.lanes_per_row >> (k + 1) for k in range(self.lanes_per_row.bit_length() - 1)]
        self.groups = [(t0, min(group, tokens - t0)) for t0 in range(0, tokens, group)]

    def _banked_slot0(self, bank_words, batch_idx, request_hist_len):
        """banked: the K window's first physical slot, S (bank ^ flush) + (flush ? 0 : P), S = R / 2."""
        bank = Int32(cute.make_tensor(bank_words + batch_idx, cute.make_layout(1))[0])
        bank_slots = self.ring_slots // 2
        return cutlass.select_(request_hist_len >= self.flush_min, (bank ^ 1) * bank_slots,
                               bank * bank_slots + request_hist_len)

    def _cursor_row(self, row):
        """x_0's row (row + CONV_POS_OFFSET) mod R_c from row = (base + hist_len) mod R_c, by one conditional subtract
        (R_c >= T + 2 >= 3)."""
        if not CONV_POS_OFFSET:
            return row
        row = row + CONV_POS_OFFSET
        return cutlass.select_(row >= self.conv_rows, row - self.conv_rows, row)

    def _line_elems(self, line, channels):
        """Element offset of conv-state line `line` (Int64): line * R_c * C (dense) or line * line_stride."""
        if self.line_stride is None:
            return Int64(line) * self.conv_rows * Int64(channels)
        return Int64(line) * Int64(self.line_stride)

    def _k_elems(self, slot, heads, head_idx, ring_slot, row, col):
        """Element offset (Int64) of K ring element [slot, head, ring_slot, row, col] (ring_slot None: slot 0):
        (((slot H + head) R + ring_slot) 3 + row) 128 + col (dense) or slot k_slot_stride + ((head R + ring_slot) 3 +
        row) 128 + col."""
        R = self.ring_slots
        if self.k_slot_stride is None:
            slot_rows = (Int64(slot) * heads + head_idx) * R
            if ring_slot is not None:
                slot_rows = slot_rows + ring_slot
            return (slot_rows * NU + row) * DK + col
        head_rows = Int64(head_idx) * R
        if ring_slot is not None:
            head_rows = head_rows + ring_slot
        return Int64(slot) * Int64(self.k_slot_stride) + ((head_rows * NU + row) * DK + col)

    def _pack_qk(self, lo, hi):
        """Two FP32 Q / K values -> one packed FP16x2 word, lo in bits 0..15."""
        return U.pack_f16x2(lo, hi)

    def _pack_v(self, lo, hi):
        """Two FP32 V values -> one packed FP16x2 word, lo in bits 0..15."""
        return U.pack_f16x2(lo, hi)

    @staticmethod
    def threads_for(vec):
        """Threads per conv CTA at `vec`: 4 norm rows + the V lanes, warp-rounded."""
        lanes_per_row = DK // vec
        return 4 * lanes_per_row + 32 * ((NU * DV // vec + 31) // 32)

    @cute.jit
    def __call__(self, x: cute.Pointer, conv_weight: cute.Pointer, conv_state: cute.Pointer, q_buf: cute.Pointer,
                 k_ring: cute.Pointer, v_buf: cute.Pointer, state_indices: cute.Pointer,
                 conv_state_indices: cute.Pointer, base: cute.Pointer, hist_len: cute.Pointer,
                 valid_len: cute.Pointer, bank_words: cute.Pointer, scale: Float32, items: Int32, heads: Int32,
                 x_pitch: Int32, lookahead: Int32, ab_offset: Int32, a_log: cute.Pointer, dt_bias: cute.Pointer,
                 log_alpha: cute.Pointer, beta: cute.Pointer, gate_prep_ctas: Int32, stream):
        self.kernel(x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices, base,
                    hist_len, valid_len, bank_words, scale, heads, x_pitch, items, lookahead, ab_offset, a_log, dt_bias,
                    log_alpha, beta, gate_prep_ctas).launch(
            grid=(items + gate_prep_ctas, 1, 1), block=(self.threads, 1, 1), stream=stream, use_pdl=self.pdl_wait,
            **({} if self.min_blocks is None else dict(min_blocks_per_mp=self.min_blocks)),
            **({} if not self.smem_bytes else dict(smem=self.smem_bytes)))

    @cute.kernel
    def kernel(self, x: cute.Pointer, conv_weight: cute.Pointer, conv_state: cute.Pointer, q_buf: cute.Pointer,
               k_ring: cute.Pointer, v_buf: cute.Pointer, state_indices: cute.Pointer,
               conv_state_indices: cute.Pointer, base: cute.Pointer, hist_len: cute.Pointer, valid_len: cute.Pointer,
               bank_words: cute.Pointer, scale: Float32, heads: Int32, x_pitch: Int32, items: Int32, lookahead: Int32,
               ab_offset: Int32, a_log: cute.Pointer, dt_bias: cute.Pointer, log_alpha: cute.Pointer,
               beta: cute.Pointer, gate_prep_ctas: Int32):
        T, R, R_c = self.tokens, self.ring_slots, self.conv_rows
        vec, num_words = self.vec, self.words_per_thread
        if cutlass.const_expr(self.shape is not None):
            heads, x_pitch = self.shape
        if cutlass.const_expr(self.trigger == "entry"):
            cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        item, _, _ = cute.arch.block_idx()
        policy_evict_first = policy_evict_last = None
        if cutlass.const_expr(self.l2so):
            if cutlass.const_expr(self.l2state == "first"):
                policy_evict_first = l2_policy("evict_first")
            policy_evict_last = l2_policy("evict_last")
        batch_idx = item // heads
        head_idx = item - batch_idx * heads
        channels = C_HEAD * heads
        # ---- role and channels of this thread (householder-major order: V [3, H, 64] | K [3, H, 128] | Q [H, 128])
        norm_role = tidx < self.norm_threads
        norm_row = tidx // self.lanes_per_row                    # 0 = Q, 1..3 = K u0..u2 (norm role)
        row_col = (tidx % self.lanes_per_row) * vec              # channel within the 128-channel row
        v_col = (tidx - self.norm_threads) * vec                 # channel within V's 192 (V role)
        v_role = (tidx >= self.norm_threads) & (tidx < self.first_prefetch_lane)
        norm_role = norm_role & (item < items)
        v_role = v_role & (item < items)
        is_q = norm_row == 0
        q_chan = q_run(head_idx, heads) + row_col
        k_chan = k_run(head_idx, norm_row - 1, heads) + row_col
        # v_col // 64 = the thread's update (its vec 4 / 8 channels stay inside one 64-channel run)
        v_chan = v_run(head_idx, v_col // DV, heads) + v_col % DV
        chan64 = Int64(cutlass.select_(norm_role, cutlass.select_(is_q, q_chan, k_chan), v_chan))

        prefetch_item = item + lookahead
        if (tidx >= self.first_prefetch_lane) & (lookahead > 0) & (prefetch_item < items) & (tidx < self.threads):
            # ---- L2 prefetch of item + lookahead by the spare lanes (uniform addresses: no waterfall)
            prefetch_batch = prefetch_item // heads
            prefetch_head = prefetch_item - prefetch_batch * heads
            prefetch_line = Int32(cute.make_tensor(conv_state_indices + prefetch_batch, cute.make_layout(1))[0])
            prefetch_pos = (Int32(cute.make_tensor(base + prefetch_batch, cute.make_layout(1))[0])
                            + Int32(cute.make_tensor(hist_len + prefetch_batch, cute.make_layout(1))[0]))
            if cutlass.const_expr(self.pdl_wait):
                cute.arch.griddepcontrol_wait()
            for t in cutlass.range_constexpr(T):
                x_row_addr = x.toint() + (Int64(prefetch_batch) * T + t) * Int64(x_pitch) * 2
                for offset, nbytes in _runs(prefetch_head, heads):
                    prefetch_l2(x_row_addr + offset * 2, nbytes)
            # A padding row's (state_indices <= null_block_id) conv_state_indices / base / hist_len need not be
            # valid: no tap hint.
            prefetch_slot = Int32(cute.make_tensor(state_indices + prefetch_batch, cute.make_layout(1))[0])
            if prefetch_slot >= self.live_min:
                for i in cutlass.range_constexpr(WIDTH - 1):
                    tap_row = (self._cursor_row(prefetch_pos - (prefetch_pos // R_c) * R_c)
                               + (R_c - (WIDTH - 1) + i))
                    tap_row = cutlass.select_(tap_row >= R_c, tap_row - R_c, tap_row)
                    if cutlass.const_expr(self.line_stride is None):
                        tap_addr = conv_state.toint() + ((Int64(prefetch_line) * R_c + tap_row) * Int64(channels)) * 2
                    else:
                        tap_addr = conv_state.toint() + (Int64(prefetch_line) * Int64(self.line_stride)
                                                         + Int64(tap_row) * Int64(channels)) * 2
                    for offset, nbytes in _runs(prefetch_head, heads):
                        prefetch_l2(tap_addr + offset * 2, nbytes)

        if item >= items:
            # ---- gate prep: CTAs [items, items + gate_prep_ctas) do only the gate math, one thread per (token row,
            # chunk of PH = gate_prep_heads heads): FP32 results for log_alpha (PH) and beta (3 PH contiguous values),
            # as vectors on the vector path. No conv CTA does gate math.
            if cutlass.const_expr(self.pdl_wait):
                cute.arch.griddepcontrol_wait()
            PH = self.gate_prep_heads
            num_head_chunks = (heads + PH - 1) // PH
            job = (item - items) * self.threads + tidx
            token_row = job // num_head_chunks
            head_chunk = job - token_row * num_head_chunks
            if token_row < (items // heads) * T:
                head0 = head_chunk * PH
                logit_addr = x.toint() + (Int64(token_row) * Int64(x_pitch) + Int64(ab_offset) + head0) * 2
                out_index = Int64(token_row) * heads + head0
                if cutlass.const_expr(self.gate_prep_vec):
                    # PH = 2 (H and ab_offset even): 4-B logit loads, one 8-B A_log / dt_bias load each and 8-B
                    # stores.
                    b_words = [gload(logit_addr + Int64(u * heads) * 2, PH // 2) for u in range(NU)]
                    a_words = gload(logit_addr + Int64(NU * heads) * 2, PH // 2)
                    a_log_words = gload(a_log.toint() + Int64(head0) * 4, PH)
                    dt_bias_words = gload(dt_bias.toint() + Int64(head0) * 4, PH)
                    log_alpha_bits = [log_alpha_bf16_half(a_words[j // 2], j % 2, dt_bias_words[j], a_log_words[j])
                                      for j in range(PH)]
                    gstore(log_alpha.toint() + out_index * 4, log_alpha_bits)
                    beta_bits = [sigmoid_bf16_half(b_words[k % NU][(k // NU) // 2], (k // NU) % 2)
                                 for k in range(PH * NU)]
                    for i in cutlass.range_constexpr(NU):
                        gstore(beta.toint() + (out_index * NU + PH * i) * 4, beta_bits[PH * i:PH * i + PH])
                else:
                    # Load-first: all (NU + 1) PH logits and PH A_log / dt_bias words first (heads >= H read head
                    # H - 1: in bounds, no branch), then the math, then the stores (predicated on head < H). No load
                    # follows a store, so none waits on one.
                    hs = [sel(head0 + j < heads, head0 + j, heads - 1, Int32) for j in range(PH)]
                    a_l = [gmem_scalar(BFloat16, logit_addr + (Int64(hs[j] - head0) + NU * heads) * 2, 2)[0]
                           for j in range(PH)]
                    b_l = [[gmem_scalar(BFloat16, logit_addr + (Int64(hs[j] - head0) + u * heads) * 2, 2)[0]
                            for u in range(NU)] for j in range(PH)]
                    a_log_l = [gmem_scalar(Float32, a_log.toint() + Int64(hs[j]) * 4, 4)[0] for j in range(PH)]
                    dt_bias_l = [gmem_scalar(Float32, dt_bias.toint() + Int64(hs[j]) * 4, 4)[0] for j in range(PH)]
                    la_v = [log_alpha_of(Float32(a_l[j]), Float32(dt_bias_l[j]), Float32(a_log_l[j]))
                            for j in range(PH)]
                    beta_v = [[sigmoid_of(Float32(b_l[j][u])) for u in range(NU)] for j in range(PH)]
                    for j in cutlass.range_constexpr(PH):
                        if head0 + j < heads:
                            gmem_scalar(Float32, log_alpha.toint() + (out_index + j) * 4, 4)[0] = la_v[j]
                            for u in cutlass.range_constexpr(NU):
                                gmem_scalar(Float32, beta.toint() + ((out_index + j) * NU + u) * 4, 4)[0] = \
                                    beta_v[j][u]

        if cutlass.const_expr(self.diet_path):
            # ---- diet path (stage regs | smem, ring). Same values in the same FP order as the plain regs / smem paths
            # below; the code shape differs:
            #   hoist  (always on in this path): the norm / V role branch is taken once, outside the token loop, so each
            #          role's T tokens are one straight-line block (the plain path branches per token group: a
            #          reconvergence region per group the scheduler cannot overlap) and the store predicates are per
            #          token (t < num_valid);
            #   wrap_addr  output and conv-state row addresses as (base, wrapped base) + t * stride: a select per token
            #          instead of the ring index arithmetic and a 64-bit multiply-add per token;
            #   unsigned_mod  unsigned ring modulo (b + P >= 0 by contract) and, with R_c | R,
            #          the conv-ring row of x_0 from the K-ring slot (b + P) mod R by conditional subtracts (one
            #          division instead of two);
            #   state_from_window  (smem) each x row is written to the conv state from the window registers when the
            #          token loop first loads it (no second shared-memory read of the rows after the loop).
            diet = self.diet
            use_smem = self.stage == "smem"
            role = norm_role | v_role
            if cutlass.const_expr(use_smem):
                smem = utils.SmemAllocator()
                sRows = smem.allocate_tensor(Uint32, cute.make_layout((WIDTH - 1 + T) * self.row_words),
                                             byte_alignment=16)
                my_smem_addr = sRows.iterator.toint() + tidx * (num_words * 4)     # this thread's slot in row 0
                smem_row_bytes = self.row_words * 4
            if role:
                slot = Int32(cute.make_tensor(state_indices + batch_idx, cute.make_layout(1))[0])
                num_valid = Int32(cute.make_tensor(valid_len + batch_idx, cute.make_layout(1))[0])
                conv_line = Int32(cute.make_tensor(conv_state_indices + batch_idx, cute.make_layout(1))[0])
                ring_base = Int32(cute.make_tensor(base + batch_idx, cute.make_layout(1))[0])
                request_hist_len = Int32(cute.make_tensor(hist_len + batch_idx, cute.make_layout(1))[0])
                x0_pos = ring_base + request_hist_len
                active = (slot >= self.live_min) & (num_valid > 0)
                if active:
                    # (inactive / padding rows: nothing; the weights are loaded here so ptxas keeps them ahead of the
                    # x-row wait instead of sinking them into the compute block)
                    weight_addr = conv_weight.toint() + chan64 * (WIDTH * 2)
                    weight_words = []
                    for i in cutlass.range_constexpr(vec // 2):
                        weight_words += gload(weight_addr + 16 * i, 4)
                    state_row_bytes = Int64(channels) * 2
                    # ---- ring positions: window_slot0 = (b + P) mod R (K ring slot of token 0),
                    #      conv_row0 = (b + P) mod R_c (conv row of x_0, before the + 3)
                    if cutlass.const_expr(self.banked):
                        window_slot0 = self._banked_slot0(bank_words, batch_idx, request_hist_len)
                        if cutlass.const_expr("unsigned_mod" in diet):
                            pos_u32 = Uint32(x0_pos)
                            conv_row0 = Int32(pos_u32 - (pos_u32 // Uint32(R_c)) * Uint32(R_c))
                        else:
                            conv_row0 = x0_pos - (x0_pos // R_c) * R_c
                    elif cutlass.const_expr("unsigned_mod" in diet):
                        k_pos_u32 = Uint32(ring_base + request_hist_len)
                        window_slot0 = Int32(k_pos_u32 - (k_pos_u32 // Uint32(R)) * Uint32(R))
                        if cutlass.const_expr(R % R_c == 0):
                            conv_row0 = window_slot0
                            for _k in cutlass.range_constexpr(R // R_c - 1):
                                conv_row0 = cutlass.select_(conv_row0 >= R_c, conv_row0 - R_c, conv_row0)
                        else:
                            pos_u32 = Uint32(x0_pos)
                            conv_row0 = Int32(pos_u32 - (pos_u32 // Uint32(R_c)) * Uint32(R_c))
                    else:
                        window_slot0 = ring_base + request_hist_len
                        window_slot0 = window_slot0 - (window_slot0 // R) * R
                        conv_row0 = x0_pos - (x0_pos // R_c) * R_c
                    conv_row0 = self._cursor_row(conv_row0)    # x_0's row: (base + hist_len + 3) mod R_c
                    tap_rows = []
                    for i in cutlass.range_constexpr(WIDTH - 1):
                        row = conv_row0 + (R_c - (WIDTH - 1) + i)
                        tap_rows.append(cutlass.select_(row >= R_c, row - R_c, row))
                    early_taps = []
                    if cutlass.const_expr(self.taps_early):
                        # ---- taps_early: the conv-state taps (not produced by the predecessor) before the PDL wait
                        if cutlass.const_expr(use_smem):
                            early_state_addr = conv_state.toint() + (self._line_elems(conv_line, channels)
                                                                     + chan64) * 2
                            for i in cutlass.range_constexpr(WIDTH - 1):
                                stage_g2s(early_state_addr + Int64(tap_rows[i]) * state_row_bytes,
                                          my_smem_addr + i * smem_row_bytes, num_words)
                        else:
                            early_state_addr = conv_state.toint() + (self._line_elems(conv_line, channels)
                                                                     + chan64) * 2
                            for i in cutlass.range_constexpr(WIDTH - 1):
                                early_taps.append(gload(early_state_addr + Int64(tap_rows[i]) * state_row_bytes,
                                                        num_words))
                    if cutlass.const_expr(self.pdl_wait):
                        cute.arch.griddepcontrol_wait()
                    x_addr = x.toint() + (Int64(batch_idx) * T * Int64(x_pitch) + chan64) * 2
                    x_row = Int64(x_pitch) * 2
                    state_addr = conv_state.toint() + (self._line_elems(conv_line, channels) + chan64) * 2
                    xs = []
                    if cutlass.const_expr(use_smem):
                        for t in cutlass.range_constexpr(T):
                            stage_g2s(x_addr + t * x_row, my_smem_addr + (WIDTH - 1 + t) * smem_row_bytes, num_words)
                        if cutlass.const_expr(not self.taps_early):
                            for i in cutlass.range_constexpr(WIDTH - 1):
                                stage_g2s(state_addr + Int64(tap_rows[i]) * state_row_bytes,
                                          my_smem_addr + i * smem_row_bytes, num_words)
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(0)
                    else:
                        xs = [gload(x_addr + t * x_row, num_words) for t in range(T)]
                    taps = []
                    if cutlass.const_expr(not use_smem):
                        taps = (early_taps if cutlass.const_expr(self.taps_early)
                                else [gload(state_addr + Int64(tap_rows[i]) * state_row_bytes, num_words)
                                      for i in range(WIDTH - 1)])
                    # ---- conv-state row addresses of tokens t < T: rows (conv_row0 + t) mod R_c
                    if cutlass.const_expr("wrap_addr" in diet):
                        state_addr_lo = state_addr + Int64(conv_row0) * state_row_bytes
                        state_addr_wrapped = state_addr_lo - Int64(R_c) * state_row_bytes
                        state_row_addrs = [cutlass.select_(conv_row0 >= R_c - t, state_addr_wrapped, state_addr_lo)
                                           + Int64(t) * state_row_bytes for t in range(T)]
                    else:
                        state_row_addrs = []
                        for t in cutlass.range_constexpr(T):
                            row = conv_row0 + t
                            row = cutlass.select_(row >= R_c, row - R_c, row)
                            state_row_addrs.append(state_addr + Int64(row) * state_row_bytes)
                    request_head = Int64(batch_idx) * heads + head_idx
                    if norm_role:
                        qk_scale = cutlass.select_(is_q, scale, Float32(1.0))
                        if cutlass.const_expr("wrap_addr" in diet):
                            k_window = k_ring.toint() + self._k_elems(slot, heads, head_idx, window_slot0,
                                                                      norm_row - 1, row_col) * 2
                            out_addr = cutlass.select_(is_q, q_buf.toint() + ((request_head * T) * DK + row_col) * 2,
                                                       k_window)
                            out_stride = cutlass.select_(is_q, Int32(DK * 2), Int32(NU * DK * 2))
                            if cutlass.const_expr(not self.banked):
                                out_addr_wrapped = cutlass.select_(is_q, out_addr, k_window - Int64(R * NU * DK * 2))
                                first_wrapped_token = cutlass.select_(is_q, Int32(T), Int32(R) - window_slot0)
                        else:
                            q_addr = q_buf.toint() + ((request_head * T) * DK + row_col) * 2
                            k_addr = k_ring.toint() + self._k_elems(slot, heads, head_idx, None, norm_row - 1,
                                                                    row_col) * 2
                        window = {}
                        for t0, G in self.groups:
                            for i in cutlass.range_constexpr(t0, t0 + G + WIDTH - 1):
                                if cutlass.const_expr(i not in window):
                                    window[i] = (sload(my_smem_addr + i * smem_row_bytes, num_words) if use_smem
                                                 else (taps + xs)[i])
                                    if cutlass.const_expr(use_smem and "state_from_window" in diet
                                                          and i >= WIDTH - 1):
                                        if i - (WIDTH - 1) < num_valid:
                                            gstore_l2_hint(state_row_addrs[i - (WIDTH - 1)], window[i],
                                                           policy_evict_first)
                            ys = conv_silu(weight_words, window, t0, G, vec, self.silu)
                            sum_sq = butterfly_sums(sum_squares(ys, vec), self.shfl_offsets)
                            for tt in cutlass.range_constexpr(G):
                                t = t0 + tt
                                inv_norm = l2norm_scale(sum_sq[tt], qk_scale)
                                y = ys[tt]
                                out_words = []
                                for c in cutlass.range_constexpr(0, vec, 2):
                                    o0, o1 = cute.arch.mul_packed_f32x2((y[c], y[c + 1]), (inv_norm, inv_norm))
                                    out_words.append(self._pack_qk(o0, o1))
                                if cutlass.const_expr("wrap_addr" in diet and self.banked):
                                    out_addr_t = out_addr + Int64(out_stride * t)
                                elif cutlass.const_expr("wrap_addr" in diet):
                                    out_addr_t = cutlass.select_(first_wrapped_token <= t, out_addr_wrapped, out_addr) \
                                        + Int64(out_stride * t)
                                else:
                                    row = window_slot0 + t
                                    if cutlass.const_expr(not self.banked):
                                        row = cutlass.select_(row >= R, row - R, row)
                                    out_addr_t = cutlass.select_(is_q, q_addr + Int64(t * DK * 2),
                                                                 k_addr + Int64(row) * (NU * DK * 2))
                                if t < num_valid:
                                    gstore_l2_hint(out_addr_t, out_words, policy_evict_last)
                    else:
                        v_addr = v_buf.toint() + ((request_head * T) * (NU * DV) + v_col) * 2
                        window = {}
                        for t0, G in self.groups:
                            for i in cutlass.range_constexpr(t0, t0 + G + WIDTH - 1):
                                if cutlass.const_expr(i not in window):
                                    window[i] = (sload(my_smem_addr + i * smem_row_bytes, num_words) if use_smem
                                                 else (taps + xs)[i])
                                    if cutlass.const_expr(use_smem and "state_from_window" in diet
                                                          and i >= WIDTH - 1):
                                        if i - (WIDTH - 1) < num_valid:
                                            gstore_l2_hint(state_row_addrs[i - (WIDTH - 1)], window[i],
                                                           policy_evict_first)
                            ys = conv_silu(weight_words, window, t0, G, vec, self.silu)
                            for tt in cutlass.range_constexpr(G):
                                t = t0 + tt
                                y = ys[tt]
                                out_words = [self._pack_v(y[c], y[c + 1]) for c in range(0, vec, 2)]
                                if t < num_valid:
                                    gstore_l2_hint(v_addr + Int64(t * NU * DV * 2), out_words, policy_evict_last)
                    if cutlass.const_expr(not (use_smem and "state_from_window" in diet)):
                        # ---- ring conv state: rows (conv_row0 + t) mod R_c <- x_t, t < num_valid (taps read above)
                        for t in cutlass.range_constexpr(T):
                            x_words = sload(my_smem_addr + (WIDTH - 1 + t) * smem_row_bytes, num_words) if use_smem \
                                else xs[t]
                            if t < num_valid:
                                gstore_l2_hint(state_row_addrs[t], x_words, policy_evict_first)

        if cutlass.const_expr(self.stage == "regs" and not self.diet_path):
            if norm_role | v_role:
                # ---- metadata (not produced by the predecessor)
                slot = Int32(cute.make_tensor(state_indices + batch_idx, cute.make_layout(1))[0])
                conv_line = Int32(cute.make_tensor(conv_state_indices + batch_idx, cute.make_layout(1))[0])
                ring_base = Int32(cute.make_tensor(base + batch_idx, cute.make_layout(1))[0])
                request_hist_len = Int32(cute.make_tensor(hist_len + batch_idx, cute.make_layout(1))[0])
                num_valid = Int32(cute.make_tensor(valid_len + batch_idx, cute.make_layout(1))[0])
                x0_pos = ring_base + request_hist_len
                # ---- weights: vec channels x 4 taps = 2*vec words; word 2c + j//2 holds taps (j, j+1) of channel c
                weight_addr = conv_weight.toint() + chan64 * (WIDTH * 2)
                weight_words = []
                for i in cutlass.range_constexpr(vec // 2):
                    weight_words += gload(weight_addr + 16 * i, 4)
                early_taps = []
                if cutlass.const_expr(self.taps_early):
                    # ---- taps_early: the conv-state taps (not produced by the predecessor) before the PDL wait;
                    # inactive / padding rows read line 0 at in-range rows (never used)
                    early_active = (slot >= self.live_min) & (num_valid > 0)
                    early_state_addr = conv_state.toint() + (
                        self._line_elems(cutlass.select_(early_active, conv_line, 0), channels) + chan64) * 2
                    early_pos = cutlass.select_(early_active, x0_pos, 1)
                    for i in cutlass.range_constexpr(WIDTH - 1):
                        early_tap_row = (self._cursor_row(early_pos - (early_pos // R_c) * R_c)
                                         + (R_c - (WIDTH - 1) + i))
                        early_tap_row = cutlass.select_(early_tap_row >= R_c, early_tap_row - R_c, early_tap_row)
                        early_taps.append(gload(early_state_addr + Int64(early_tap_row) * (Int64(channels) * 2),
                                                num_words))
                if cutlass.const_expr(self.pdl_wait):
                    cute.arch.griddepcontrol_wait()
                # ---- x rows (independent of the metadata; t >= num_valid rows are inside the padded allocation)
                x_addr = x.toint() + (Int64(batch_idx) * T * Int64(x_pitch) + chan64) * 2
                x_row = Int64(x_pitch) * 2
                xs = [gload(x_addr + t * x_row, num_words) for t in range(T)]
                if (slot >= self.live_min) & (num_valid > 0):
                    # ---- conv-state taps (rows x0_pos - 3 .. x0_pos - 1): the only metadata-dependent loads
                    state_row_bytes = Int64(channels) * 2
                    state_addr = conv_state.toint() + (self._line_elems(conv_line, channels) + chan64) * 2
                    conv_row0 = self._cursor_row(x0_pos - (x0_pos // R_c) * R_c)
                    tap_rows = []
                    for i in cutlass.range_constexpr(WIDTH - 1):
                        row = conv_row0 + (R_c - (WIDTH - 1) + i)
                        tap_rows.append(cutlass.select_(row >= R_c, row - R_c, row))
                    if cutlass.const_expr(self.taps_ef and not self.taps_early):
                        taps_policy = l2_policy("evict_first")
                        taps = [load_hint(state_addr + Int64(tap_rows[i]) * state_row_bytes, num_words, taps_policy)
                                for i in range(WIDTH - 1)]
                    else:
                        taps = (early_taps if cutlass.const_expr(self.taps_early)
                                else [gload(state_addr + Int64(tap_rows[i]) * state_row_bytes, num_words)
                                      for i in range(WIDTH - 1)])
                    window = taps + xs
                    if cutlass.const_expr(self.banked):
                        window_slot0 = self._banked_slot0(bank_words, batch_idx, request_hist_len)
                    else:
                        window_slot0 = ring_base + request_hist_len
                        window_slot0 = window_slot0 - (window_slot0 // R) * R
                    request_head = Int64(batch_idx) * heads + head_idx
                    q_addr = q_buf.toint() + ((request_head * T) * DK + row_col) * 2
                    k_addr = k_ring.toint() + self._k_elems(slot, heads, head_idx, None, norm_row - 1, row_col) * 2
                    v_addr = v_buf.toint() + ((request_head * T) * (NU * DV) + v_col) * 2
                    qk_scale = cutlass.select_(is_q, scale, Float32(1.0))
                    for t0, G in self.groups:
                        self._compute_group(window, weight_words, t0, G, num_valid, norm_role, is_q, qk_scale, q_addr,
                                            k_addr, v_addr, window_slot0, policy_evict_last)
                    # ---- ring conv state: rows (x0_pos + t) mod R_c <- x_t, t < num_valid (taps read above)
                    for t in cutlass.range_constexpr(T):
                        row = conv_row0 + t
                        row = cutlass.select_(row >= R_c, row - R_c, row)
                        if t < num_valid:
                            gstore_l2_hint(state_addr + Int64(row) * state_row_bytes, window[WIDTH - 1 + t],
                                           policy_evict_first)

        if cutlass.const_expr(self.stage == "smem" and not self.diet_path):
            # ---- stage="smem": every thread loads its weights (prefetch lanes: in-bounds duplicates; gate-prep CTAs:
            # channel 0) and every conv-CTA thread the metadata; the role threads cp.async their x rows (after the PDL
            # wait) and conv-state tap rows into shared memory, row-major [tap0..2, x_0..x_{T-1}] x (704 channels),
            # each thread's vec channels at its own 16 B (8 B) slot; the token groups read their window rows back.
            smem = utils.SmemAllocator()
            sRows = smem.allocate_tensor(Uint32, cute.make_layout((WIDTH - 1 + T) * self.row_words), byte_alignment=16)
            my_smem_addr = sRows.iterator.toint() + tidx * (num_words * 4)         # this thread's slot in row 0
            smem_row_bytes = self.row_words * 4
            conv_cta = item < items
            slot = Int32(-1)
            num_valid = Int32(0)
            conv_line = Int32(0)
            ring_base = Int32(0)
            request_hist_len = Int32(0)
            x0_pos = Int32(0)
            if conv_cta:                                                     # (gate-prep CTAs: no request row)
                slot = Int32(cute.make_tensor(state_indices + batch_idx, cute.make_layout(1))[0])
                num_valid = Int32(cute.make_tensor(valid_len + batch_idx, cute.make_layout(1))[0])
                conv_line = Int32(cute.make_tensor(conv_state_indices + batch_idx, cute.make_layout(1))[0])
                ring_base = Int32(cute.make_tensor(base + batch_idx, cute.make_layout(1))[0])
                request_hist_len = Int32(cute.make_tensor(hist_len + batch_idx, cute.make_layout(1))[0])
                x0_pos = ring_base + request_hist_len
            active = (slot >= self.live_min) & (num_valid > 0)
            role = norm_role | v_role
            weight_addr = conv_weight.toint() + cutlass.select_(conv_cta, chan64, Int64(0)) * (WIDTH * 2)
            weight_words = []
            for i in cutlass.range_constexpr(vec // 2):
                weight_words += gload(weight_addr + 16 * i, 4)
            x_row = Int64(x_pitch) * 2
            state_row_bytes = Int64(channels) * 2
            state_addr = conv_state.toint() + (self._line_elems(conv_line, channels) + chan64) * 2
            conv_row0 = Int32(0)
            conv_row0 = self._cursor_row(x0_pos - (x0_pos // R_c) * R_c)
            if cutlass.const_expr(self.taps_early):
                # ---- taps_early: the tap rows' cp.async before the PDL wait (not produced by the predecessor)
                if role & active:
                    for i in cutlass.range_constexpr(WIDTH - 1):
                        early_tap_row = conv_row0 + (R_c - (WIDTH - 1) + i)
                        early_tap_row = cutlass.select_(early_tap_row >= R_c, early_tap_row - R_c, early_tap_row)
                        stage_g2s(state_addr + Int64(early_tap_row) * state_row_bytes,
                                  my_smem_addr + i * smem_row_bytes, num_words)
            if cutlass.const_expr(self.pdl_wait):
                cute.arch.griddepcontrol_wait()
            x_addr = x.toint() + (Int64(batch_idx) * T * Int64(x_pitch) + chan64) * 2
            if role:
                for t in cutlass.range_constexpr(0, T):
                    stage_g2s(x_addr + t * x_row, my_smem_addr + (WIDTH - 1 + t) * smem_row_bytes, num_words)
                if cutlass.const_expr(not self.taps_early):
                    if active:
                        for i in cutlass.range_constexpr(WIDTH - 1):
                            row = conv_row0 + (R_c - (WIDTH - 1) + i)
                            row = cutlass.select_(row >= R_c, row - R_c, row)
                            stage_g2s(state_addr + Int64(row) * state_row_bytes, my_smem_addr + i * smem_row_bytes,
                                      num_words)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(self.banked):
                window_slot0 = Int32(0)
                if conv_cta:
                    window_slot0 = self._banked_slot0(bank_words, batch_idx, request_hist_len)
            else:
                window_slot0 = ring_base + request_hist_len
                window_slot0 = window_slot0 - (window_slot0 // R) * R
            request_head = Int64(batch_idx) * heads + head_idx
            q_addr = q_buf.toint() + ((request_head * T) * DK + row_col) * 2
            k_addr = k_ring.toint() + self._k_elems(slot, heads, head_idx, None, norm_row - 1, row_col) * 2
            v_addr = v_buf.toint() + ((request_head * T) * (NU * DV) + v_col) * 2
            qk_scale = cutlass.select_(is_q, scale, Float32(1.0))
            if role & active:
                window = {}
                for t0, G in self.groups:
                    for i in cutlass.range_constexpr(t0, t0 + G + WIDTH - 1):
                        if cutlass.const_expr(i not in window):
                            window[i] = sload(my_smem_addr + i * smem_row_bytes, num_words)
                    self._compute_group(window, weight_words, t0, G, num_valid, norm_role, is_q, qk_scale, q_addr,
                                        k_addr, v_addr, window_slot0, policy_evict_last)
                state_rows = {i: sload(my_smem_addr + i * smem_row_bytes, num_words)
                              for i in range(WIDTH - 1, WIDTH - 1 + T)}
                for t in cutlass.range_constexpr(0, T):
                    row = conv_row0 + t
                    row = cutlass.select_(row >= R_c, row - R_c, row)
                    if t < num_valid:
                        gstore_l2_hint(state_addr + Int64(row) * state_row_bytes, state_rows[WIDTH - 1 + t],
                                       policy_evict_first)

    @cute.jit
    def _compute_group(self, window, weight_words, t0, G, num_valid, norm_role, is_q, qk_scale, q_addr, k_addr, v_addr,
                       window_slot0, policy_evict_last):
        """Plain paths: conv + SiLU of tokens t0 .. t0 + G - 1 (independent chains), then the norm role's sum of
        squares, butterflies, rsqrt and scaled Q / K stores, or the V role's stores (t < num_valid)."""
        T, R, vec = self.tokens, self.ring_slots, self.vec
        ys = conv_silu(weight_words, window, t0, G, vec, self.silu)
        if norm_role:
            words, addrs = [], []
            sum_sq = butterfly_sums(sum_squares(ys, vec), self.shfl_offsets)
            for tt in cutlass.range_constexpr(G):
                t = t0 + tt
                inv_norm = l2norm_scale(sum_sq[tt], qk_scale)
                y = ys[tt]
                out_words = []
                for c in cutlass.range_constexpr(0, vec, 2):
                    o0, o1 = cute.arch.mul_packed_f32x2((y[c], y[c + 1]), (inv_norm, inv_norm))
                    out_words.append(self._pack_qk(o0, o1))
                words.append(out_words)
                row = window_slot0 + t
                if cutlass.const_expr(not self.banked):
                    row = cutlass.select_(row >= R, row - R, row)
                addrs.append(cutlass.select_(is_q, q_addr + Int64(t * DK * 2), k_addr + Int64(row) * (NU * DK * 2)))
            if num_valid >= t0 + G:
                for tt in cutlass.range_constexpr(G):
                    gstore_l2_hint(addrs[tt], words[tt], policy_evict_last)
            else:
                for tt in cutlass.range_constexpr(G):
                    if t0 + tt < num_valid:
                        gstore_l2_hint(addrs[tt], words[tt], policy_evict_last)
        else:
            words, addrs = [], []
            for tt in cutlass.range_constexpr(G):
                y = ys[tt]
                words.append([self._pack_v(y[c], y[c + 1]) for c in range(0, vec, 2)])
                addrs.append(v_addr + Int64((t0 + tt) * NU * DV * 2))
            if num_valid >= t0 + G:
                for tt in cutlass.range_constexpr(G):
                    gstore_l2_hint(addrs[tt], words[tt], policy_evict_last)
            else:
                for tt in cutlass.range_constexpr(G):
                    if t0 + tt < num_valid:
                        gstore_l2_hint(addrs[tt], words[tt], policy_evict_last)


# ---------------------------------------------------------------------------------------------------- host side
_COMPILED = {}
_KERNELS = {}       # compile key -> RingConvKernel (also built into pair.SeparatePair)
# The compiled conv's arguments (prepare_conv): x, conv_weight, conv_state, q_buf, k_ring, v_buf and the six metadata
# words (state_indices, conv_state_indices, base, hist_len, valid_len, bank words) as data pointers, scale, B * H, H,
# x's row pitch, lookahead, ab_offset, then a_log, dt_bias, log_alpha, beta as data pointers, the gate-prep CTA count
# and the stream.
CONV_ARGS = 24
LAST_LAUNCH = {}
# Code-size options of the diet path (see the kernel's diet block).
DIET_OPTIONS = frozenset({"hoist", "wrap_addr", "unsigned_mod", "state_from_window"})
# Host policy, measured at H80 on B200 (item counts; B quoted at H80):
#   items <= SMALL_ITEMS (B <= 8): vec 4, which is faster there;
#   SMALL_ITEMS < items <= PREFETCH_MIN_ITEMS (B16, B32): vec 8 without the prefetch, which costs time there;
#   larger: vec 8 with the L2 prefetch LOOKAHEAD_PER_SM x #SM CTAs ahead (1-2 CTAs per SM measured best).
SMALL_ITEMS = 640
PREFETCH_MIN_ITEMS = 4096
LOOKAHEAD_PER_SM = 2
# Heads per gate-prep thread (PH), vector and scalar forms. The gate-prep CTAs run last in the grid, so one thread's
# serial gate math sets the conv's tail. On B200, PH 2 was never slower beyond noise (<= ~1 %) than the former vector
# PH 4 / 8 (T 1 / 3 / 4 / 8, H 20 / 40 / 80, 160 .. 12800 items; up to 1.5 us faster) and than scalar PH 1 / 8 at H5
# with the in_proj in front (40 .. 5120 items; scalar PH 8 was up to 7.9 us slower).
GATE_PREP_HEADS = 2


def _gmem_ptr(t, dtype=None, align=16):
    return make_ptr(dtype or _DT.get(t.dtype, Int32), t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def check_inputs(x, conv_weight, conv_state, q_buf, k_ring, v_buf, metadata, T, heads):
    """The conv's tensors: shapes, dtypes, layouts, 16-B alignment and one CUDA device; raises ValueError."""
    B = metadata[0].shape[0]
    check_conv_inputs(x, conv_weight, conv_state, T, heads)
    if x.shape[0] != B * T:
        raise ValueError("x must have B*T rows")
    if q_buf.shape != (B, heads, T, DK) or not q_buf.is_contiguous():
        raise ValueError("q_buf must be contiguous [B, H, T, 128]")
    if v_buf.shape != (B, heads, T, NU * DV) or not v_buf.is_contiguous():
        raise ValueError("v_buf must be contiguous [B, H, T, 192]")
    if k_ring.dim() != 5 or k_ring.shape[1] != heads or k_ring.shape[3:] != (NU, DK) or not is_slot_dense(k_ring):
        raise ValueError("k_ring must be a slot-dense [pool, H, R, 3, 128] (each slot contiguous, 16-B slot stride and "
                         "base)")
    if k_ring.shape[2] < T:
        raise ValueError("ring shorter than T")
    for m in metadata:
        if m.dtype != torch.int32 or m.shape != (B,) or not m.is_contiguous():
            raise ValueError("metadata must be contiguous int32 [B]")
    for t in (x, conv_weight, conv_state, q_buf, k_ring, v_buf, *metadata):
        if not t.is_cuda or t.device != x.device or t.data_ptr() % 16:
            raise ValueError("all tensors must be 16-B aligned CUDA tensors on one device")
    for t in (q_buf, k_ring, v_buf):
        if t.dtype != torch.float16:
            raise ValueError("q_buf, k_ring and v_buf must be FP16")


def resolve_config(items, device, vec=None, group=None, lookahead=None):
    """The launch configuration for `items` (= B*H), then explicit overrides (None = the default): vec 4 up to
    SMALL_ITEMS, else 8; group 2; lookahead 0 up to PREFETCH_MIN_ITEMS, else LOOKAHEAD_PER_SM x the SM count."""
    if lookahead is None:
        lookahead = 0 if items <= PREFETCH_MIN_ITEMS else (
            LOOKAHEAD_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count)
    return dict(vec=(4 if items <= SMALL_ITEMS else 8) if vec is None else vec, group=2 if group is None else group,
                lookahead=lookahead)


def check_gate_prep(x, a_log, dt_bias, log_alpha, beta, ab_offset, B, T, heads, vec_params=True, param_align=16):
    """The gate prep's tensors: FP32 a_log / dt_bias [H]; FP32 contiguous log_alpha [B, T, H] and beta [B, T, H, 3],
    16-B aligned. The vector path stores 8-B vectors into log_alpha / beta; a_log / dt_bias need param_align B (8)
    only with vec_params (the vector gate path), else 4 B. The logits (3H b then H a,
    BF16) sit at element offset ab_offset of every x row, inside x's storage."""
    for name, t, shape in (("a_log", a_log, (heads,)), ("dt_bias", dt_bias, (heads,)),
                           ("log_alpha", log_alpha, (B, T, heads)), ("beta", beta, (B, T, heads, NU))):
        if t.dtype != torch.float32 or tuple(t.shape) != shape or not t.is_contiguous() or not t.is_cuda \
                or t.device != x.device:
            raise ValueError(f"{name} must be a contiguous FP32 CUDA tensor of shape {shape}")
        # a_log / dt_bias are read as 4 PH-byte vectors only on the vector path; the scalar path reads 4-B words, so
        # dt_bias = gate_params[1] at byte offset 4H works for any H.
        need = (param_align if vec_params else 4) if name in ("a_log", "dt_bias") else 16
        if t.data_ptr() % need:
            raise ValueError(f"{name} must be {need}-B aligned")
    if ab_offset < 0 or (B * T and x.data_ptr() + 2 * ((B * T - 1) * x.stride(0) + ab_offset + (NU + 1) * heads)
                         > x.untyped_storage().data_ptr() + x.untyped_storage().nbytes()):
        raise ValueError("the b / a logits at ab_offset must lie inside x's rows (in_proj layout)")


def run_conv(x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices, base, hist_len,
             valid_len, **options):
    """One conv call: prepare_conv, then the launch (if B * H > 0). Returns (q_buf, k_ring, v_buf, conv_state)."""
    fn, args = prepare_conv(x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices, base,
                            hist_len, valid_len, **options)
    if fn is not None:
        fn(*args)
    return q_buf, k_ring, v_buf, conv_state


def prepare_conv(x, conv_weight, conv_state, q_buf, k_ring, v_buf, state_indices, conv_state_indices, base, hist_len,
                 valid_len, *, scale, tokens=8, pdl_wait=True, trigger="entry", vec=None, group=None, lookahead=None,
                 min_blocks=None, stream=None, l2so=False, a_log, dt_bias, log_alpha, beta, ab_offset=None,
                 stage="regs", l2state="first", taps_early=False, shape_const=False, diet=(), silu="ex2rcp",
                 ring_layout="canonical", ring_bank=None, flush_min=9, taps_ef=False, null_block_id=-1,
                 kernel_only=False):
    """The checks and the compiled kernel of one conv call (compiled on first use): returns (fn, args), and fn(*args)
    launches it; fn is None when B * H = 0 (nothing to launch). fn is a TVM-FFI function (host.compile_ffi) of the
    kernel's arguments in CONV_ARGS order (data pointers as ints, Python int / float scalars, then the stream: `stream`
    (a CUstream or raw handle), or the current torch stream of x's device). The pointers are checked here only.
    kernel_only: return (compile key, RingConvKernel, args) instead, without compiling (pair.SeparatePair builds it).
    One conv call (see the module docstring). conv_state is the [lines, R_c, 704H] ring. The position of x_0 is
    base + hist_len + 3 (any base >= 0), reduced mod R_c; the K slot is base + hist_len mod R. The gate prep runs in the
    same launch: log_alpha / beta from a_log / dt_bias and the logits at ab_offset of every x row (default 704H, the
    in_proj row layout [... | V K Q conv channels | b (u, h) | a]). q_buf, k_ring, v_buf and conv_state are updated in
    place.
    conv_state / k_ring: slot-dense pool tensors (host.is_slot_dense), their slot strides compiled in when not dense.
    vec / group / lookahead / min_blocks: launch overrides of resolve_config. shape_const: H and the x row pitch are
    compiled in. silu: "ex2rcp" (default here) | "tanh" (the op's default; see silu_pair).
    ring_layout="banked" (R = 2 S; flush_min compiled in): the K window goes to the request's bank
    (gdp_stages.GdpStages.ring_layout); ring_bank = the requests' bank words, int32 [B] in {0, 1}.
    null_block_id (int >= -1, compile-time; in the key when not -1): rows with state_indices <= null_block_id are
    padding (nothing read or written).
    Gate prep form: the vector path when H and ab_offset are even and a_log / dt_bias 8-B aligned, else the load-first
    scalar form; both GATE_PREP_HEADS = 2 heads per thread, same values."""
    T = int(tokens)
    heads = q_buf.shape[1]
    banked = ring_layout == "banked"
    if ring_layout not in ("canonical", "banked") or (banked and (ring_bank is None or k_ring.shape[2] % 2)):
        raise ValueError("ring_layout: canonical | banked (ring_bank, R = 2 S)")
    metadata = (state_indices, conv_state_indices, base, hist_len, valid_len)
    # The kernel's bank_words pointer: ring_bank (banked, read per request), else base (canonical, never read).
    metadata_ptrs = metadata + ((ring_bank if banked else base),)
    check_inputs(x, conv_weight, conv_state, q_buf, k_ring, v_buf, metadata, T, heads)
    B = state_indices.shape[0]
    ab_offset = C_HEAD * heads if ab_offset is None else int(ab_offset)
    # Gate prep form: H and ab_offset even (4-B logit vectors at element offset ab_offset + head0 of a 16-B aligned
    # row, check_inputs) and a_log / dt_bias 8-B aligned (one 8-B vector each) take the vector path (PH 2); otherwise
    # the load-first scalar form (4-B words; same values). Both forms: PH = GATE_PREP_HEADS. The op's dt_bias =
    # gate_params[1] sits at byte offset 4H.
    param_align = 4 * GATE_PREP_HEADS
    gate_prep_vec = heads % 2 == 0 and ab_offset % 2 == 0 and a_log.data_ptr() % param_align == 0 \
        and dt_bias.data_ptr() % param_align == 0
    check_gate_prep(x, a_log, dt_bias, log_alpha, beta, ab_offset, B, T, heads, vec_params=gate_prep_vec,
                    param_align=param_align)
    R = k_ring.shape[2]
    cfg = resolve_config(B * heads, x.device, vec=vec, group=group, lookahead=lookahead)
    capability = torch.cuda.get_device_capability(x.device)
    conv_rows = conv_state.shape[1]
    threads = RingConvKernel.threads_for(int(cfg["vec"]))
    gate_prep_ctas = -(-B * T * (-(-heads // GATE_PREP_HEADS)) // threads) if B * heads else 0
    key = (capability, T, R, bool(pdl_wait), trigger, int(cfg["vec"]), int(cfg["group"]), min_blocks, conv_rows,
           bool(l2so), bool(gate_prep_vec), stage, l2state, bool(taps_early),
           (heads, int(x.stride(0))) if shape_const else None, tuple(sorted(diet)), str(silu), ring_layout,
           int(flush_min) if banked else None, bool(taps_ef))
    # Pool slot strides (host.slot_stride; compiled in when not dense).
    line_stride, k_slot_stride = slot_stride(conv_state), slot_stride(k_ring)
    key += (line_stride, k_slot_stride)
    null_block_id = int(null_block_id)
    if null_block_id < -1:
        raise ValueError("null_block_id: an int >= -1")
    if null_block_id != -1:
        key += (("null_block_id", null_block_id),)
    if stream is None:
        stream = torch.cuda.current_stream(x.device).cuda_stream
    pointers = (x, conv_weight, conv_state, q_buf, k_ring, v_buf, *metadata_ptrs)
    gate_pointers = (a_log, dt_bias, log_alpha, beta)
    ints = (B * heads, heads, int(x.stride(0)), int(cfg["lookahead"]), ab_offset)
    # The launch arguments (CONV_ARGS order).
    args = (*(t.data_ptr() for t in pointers), float(scale), *ints, *(t.data_ptr() for t in gate_pointers),
            gate_prep_ctas, stream)
    if key not in _KERNELS:
        _KERNELS[key] = RingConvKernel(
            T, R, pdl_wait=pdl_wait, trigger=trigger, vec=int(cfg["vec"]), group=int(cfg["group"]),
            min_blocks=min_blocks, conv_rows=conv_rows, l2so=bool(l2so), gate_prep_vec=gate_prep_vec, stage=stage,
            l2state=l2state, taps_early=bool(taps_early), shape=(heads, int(x.stride(0))) if shape_const else None,
            diet=tuple(diet), silu=str(silu), ring_layout=ring_layout, flush_min=int(flush_min),
            taps_ef=bool(taps_ef), line_stride=line_stride, k_slot_stride=k_slot_stride, null_block_id=null_block_id)
    LAST_LAUNCH.update(items=B * heads, key=key, tokens=T, conv_rows=conv_rows, l2so=bool(l2so), stage=stage, gate_prep_ctas=gate_prep_ctas, **cfg)
    if kernel_only:
        return key, _KERNELS[key], args
    if key not in _COMPILED:
        compile_args = (*(_gmem_ptr(t, Int32 if i >= 6 else None) for i, t in enumerate(pointers)), Float32(scale),
                        *(Int32(i) for i in ints),
                        *(_gmem_ptr(t, Float32, (param_align if gate_prep_vec else 4) if i < 2 else 16)
                          for i, t in enumerate(gate_pointers)),
                        Int32(gate_prep_ctas))
        _COMPILED[key] = compile_ffi(_KERNELS[key], compile_arch(capability), *compile_args, make_fake_stream())
    return (_COMPILED[key] if B * heads else None), args


def fake_args(make_pointer):
    """Placeholder arguments for a CPU (compile-only) build: B64, H80, in_proj pitch 772 H, lookahead 3 x 148."""
    P = make_pointer
    return (P(BFloat16), P(BFloat16), P(BFloat16), P(Float16), P(Float16), P(Float16),
            *(P(Int32) for _ in range(6)), Float32(0.088), Int32(5120), Int32(80), Int32(61760), Int32(444),
            Int32(56320), *(P(Float32) for _ in range(4)), Int32(0))
