# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`gdp_conv_replay_materialize`: publish a request's replayed GDP state and conv window at a chosen history position
into another pool slot (prefix caching), the gdp_conv_replay counterpart of FlashInfer's Mamba-2
`flashinfer.mamba.replayssm_materialize` and GDN `gdn_prefix_materialize`.

The replay op keeps per pool slot a checkpoint S_0 and the request's history in the K / U / g rings. The state after the
first m history entries is

    S_m = exp(g[m-1]) S_0 + sum_{s < m} exp(g[m-1] - g[s]) sum_u K[s, u] U[s, u]^T      (S_0 when m = 0)

the decode flush's fold with m entries: load the history like a flush, then do the flush, into another slot. This
module computes S_m for selected requests and writes it to a destination slot, in all layers of one call, reading the
source state and rings only. It also does the conv window copy: the conv inputs of the 3 positions before that point,
history rows of the source's conv ring, go to rows 0..2 of the destination conv line (the op's "fresh after prefill"
form), so a request that starts from the destination with all-zero trackers continues exactly there.

Kernel: `MaterializeKernel`, a persistent tcgen05 kernel, 128 threads. Work items are (selected request, layer, head),
grid-strided in request order over `active_request_indices`: without `num_active` a CTA stops at the first -1 it reads
(Mamba-2: the list has a full -1 suffix), with it the walk covers num_active entries and skips -1 entries (GDN). A CTA
with no work allocates no TMEM and exits, so a step that publishes nothing costs one launch, and the cost otherwise
scales with the selected requests. One item:
  1. every load at once (one memory round trip after the metadata): the thread's 64 checkpoint values (row v, keys
     k0 .. k0 + 63: the TMEM drain's layout), its 6 + 3 16-B chunks of the 16 K / U ring entries (3 rows each) with
     the g of each U chunk's entry, and its conv-window chunks;
  2. the fold's operands -> SMEM in CuTe's UMMA layouts (MN-major, 128-B swizzle): B = the K rows as stored, A = w_s U
     rounded once to FP16 (the decode fold's operand, GdpStages._build_d; an FP32 state adds the FP16 lo part, the
     decode's fold_split), zero rows past j = 3 m;
  3. warp 0 issues the fold on the tensor cores, one tcgen05 MMA M64 N128 K16 per needed step (CuTe's MmaF16BF16Op,
     A and B from SMEM, FP32 accumulator in 128 TMEM columns; FP32 state: a second pass with the lo part), committed to
     an mbarrier; every thread drains its row (tcgen05.ld 16x32bx2), forms exp(g[m-1]) S_0 + acc in FP32 and rounds it
     once to the state's dtype (gdp_conv_replay's flush rounding: stochastic with the shared seed, or to nearest; FP32
     stored as is); m = 0 stores the loaded bytes;
  4. the conv window copy: every thread loads its rows in step 1, a CTA barrier follows (on every path, m = 0
     included), and the stores come after it, so dst == src is safe (the barrier orders the threads' loads before any
     thread's stores).
The decode flush folds the same operands on tcgen05 inside the warp-specialized replay pipeline (A in TMEM, per key
half); the published state is close to, but not bit-identical with, the checkpoint a flush at the same position stores.
Ring slots come from the `GdpStages` helpers of the replay kernels (`_ring_origin`, `_ring_wrap`; `_ring_cursor` here
reduces any base mod R).

Selection takes Mamba-2's arrays: src_slots / dst_slots [L, B] (GDN's [B] is L = 1), replay_prefix_len [B] and
active_request_indices [B], plus GDN's optional num_active [1]; a slot <= null_block_id (the package's padding rule,
as in gdp_conv_replay) or a prefix outside [0, min(16, ring span)] skips the row (nothing written), as Mamba-2 and GDN
skip. dst may equal src (an in-place publish, which vLLM's align lifecycle issues when the live block is the boundary
block), with m == the request's post-commit hist_len.
"""
from __future__ import annotations

from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Boolean, Float16, Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05
from cutlass.utils import blackwell_helpers as sm100_utils
from cutlass.cute.runtime import make_ptr

from ._ptx import ex2_approx, pack_bf16x2_rs
from ._umma import U
from .conv_math import C_HEAD, DK, DV, LOG2E, NU
from .gdp_stages import RING_LAYOUTS, STATE_DTYPES, GdpStages, _private_copy
from .host import SLOTS_PER_SM, compile_arch, is_slot_dense, stream_of
from .ops import gload, gmem_scalar, gstore, sstore

__all__ = ["gdp_conv_replay_materialize", "gdp_conv_replay_materialize_tables", "GdpConvReplayMaterializeTables",
           "MAX_PREFIX"]

# Longest history a materialization replays: hist_len <= min(16, R - T) (op.py); the fold's K extent is 3 x 16 = 48.
MAX_PREFIX = 16
THREADS = 128
_K_ROWS = MAX_PREFIX * NU                 # 48 fold rows j = 3 s + u
_K_CHUNKS_PER_THREAD = _K_ROWS * DK // 8 // THREADS     # 6 16-B chunks of K rows per thread
_U_CHUNKS_PER_THREAD = _K_ROWS * DV // 8 // THREADS     # 3 16-B chunks of U rows per thread
_DRAIN_KEYS = DK // 2                     # accumulator values per thread: one row v, 64 adjacent keys
_TMEM_COLS = 128                          # the 64 x 128 FP32 accumulator (M = 64 uses 128 columns of N = 128)
_ELEM_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
_COMPILED = {}


def _conv_runs(heads):
    """(channel offset multiplier for the head, channel offset, channels) of the 7 runs of a head in the conv channel
    order V [3, H, 64] | K [3, H, 128] | Q [H, 128] (conv_math.v_run / k_run / q_run): channel = offset + head *
    mult."""
    runs = [(DV, u * heads * DV, DV) for u in range(NU)]
    runs += [(DK, NU * heads * DV + u * heads * DK, DK) for u in range(NU)]
    runs += [(DK, NU * heads * (DV + DK), DK)]
    return runs


class MaterializeKernel(GdpStages):
    """See the module docstring. Compile-time: heads H, ring slots R, ring layout, state dtype, conv-state rows R_c,
    null_block_id (GdpStages.live_min: slots <= null_block_id are padding, as in the replay kernels),
    stochastic_rounding (the decode flush's shared-seed SR), has_num_active (a num_active device scalar bounds the
    walk) and the grid."""

    def __init__(self, *, heads: int, ring_slots: int, ring_layout: str, state_dtype: str, conv_rows: int,
                 null_block_id: int, stochastic_rounding: bool, has_num_active: bool, grid_ctas: int,
                 ctas_per_sm: int = 1):
        self.ctas_per_sm = ctas_per_sm
        self.heads, self.ring_slots, self.ring_layout = heads, ring_slots, ring_layout
        self.state_dtype = state_dtype
        self.conv_rows, self.null_block_id, self.grid_ctas = conv_rows, null_block_id, grid_ctas
        self.stochastic_rounding = bool(stochastic_rounding) and state_dtype != "float32"
        self.has_num_active = bool(has_num_active)

    @property
    def max_prefix(self):
        """The longest prefix a row may ask for (compile-time): MAX_PREFIX (the fold's 48-row K extent), and at most the
        history's ring span, so every slot stays in the ring: canonical R (origin < R, origin + m - 1 < 2 R: one
        conditional subtract, _ring_wrap), banked S = R / 2 (S bank + m - 1 < 2 S). A row with m outside
        [0, max_prefix] is skipped (Mamba-2's count > MAX_WINDOW, GDN's count > W_RING)."""
        return min(MAX_PREFIX, self.bank_slots if self.banked else self.ring_slots)

    def _ring_cursor(self, base):
        """Canonical: history entry 0's ring slot, base mod R for any base >= 0 (a constant-divisor modulo, so callers
        pass their cursor as is, whatever modulus it wraps at); banked: unused."""
        if cutlass.const_expr(self.banked):
            return base
        return Int32(Uint32(base) % Uint32(self.ring_slots))

    def _fold_mma(self):
        """The fold's tcgen05 MMA (CuTe built-in): acc [M = 64 rows v, N = 128 keys] = A [64, K] B [128, K] over
        K = j = 3 s + u, FP16 operands from SMEM, both MN-major (A = w_s U^T, v contiguous; B = K rows, keys
        contiguous: the ring rows' own order), FP32 accumulation in TMEM. The decode flush folds the same operands per
        key half with A in TMEM (GdpStages._make_tiled_mmas' tiled_mma_fold)."""
        return cute.make_tiled_mma(tcgen05.MmaF16BF16Op(
            Float16, Float32, (DV, DK), tcgen05.CtaGroup.ONE, tcgen05.OperandSource.SMEM, OperandMajorMode.MN,
            OperandMajorMode.MN))

    @cute.jit
    def __call__(self, state_ptrs: cute.Pointer, state_strides: cute.Pointer, k_ptrs: cute.Pointer,
                 k_strides: cute.Pointer, u_ptrs: cute.Pointer, u_strides: cute.Pointer, g_ptrs: cute.Pointer,
                 g_strides: cute.Pointer, conv_ptrs: cute.Pointer, conv_strides: cute.Pointer,
                 src_slots: cute.Pointer, dst_slots: cute.Pointer, base: cute.Pointer, prefix_len: cute.Pointer,
                 active: cute.Pointer, num_active: cute.Pointer, bank: cute.Pointer, seed: cute.Pointer,
                 layers: Int32, batch: Int32, stream):
        tables = (state_ptrs, state_strides, k_ptrs, k_strides, u_ptrs, u_strides, g_ptrs, g_strides, conv_ptrs,
                  conv_strides)
        tiled_mma = self._fold_mma()
        a_layout = sm100_utils.make_smem_layout_a(tiled_mma, (DV, DK, _K_ROWS), Float16, 1)
        b_layout = sm100_utils.make_smem_layout_b(tiled_mma, (DV, DK, _K_ROWS), Float16, 1)
        # _operand_address applies the 128-B swizzle (FP16 MN-major with MN >= 64: CuTe's SW128 atom)
        assert str(a_layout.inner) == str(b_layout.inner) == str(cute.make_swizzle(3, 4, 3)), (a_layout, b_layout)
        # A grid of more than one CTA per SM (max_ctas) takes the register bound for SLOTS_PER_SM (4) resident CTAs
        # (the TMEM budget, 4 x 128 columns) so it runs in one wave; the default grid (one per SM) takes none and so
        # spills nothing. preferred_smem_carveout -1 keeps the driver's default carveout and spares the DSL a device
        # query at compile time (it reads the SM's shared memory size for min_blocks_per_mp > 1 otherwise).
        bound = dict(min_blocks_per_mp=SLOTS_PER_SM, preferred_smem_carveout=-1) if self.ctas_per_sm > 1 else {}
        self.kernel(*tables, src_slots, dst_slots, base, prefix_len, active, num_active, bank, seed, layers, batch,
                    tiled_mma, a_layout, b_layout).launch(grid=(self.grid_ctas, 1, 1), block=(THREADS, 1, 1),
                                                          stream=stream, **bound)

    @cute.jit
    def _table(self, ptrs, strides, layer):
        """Layer `layer`'s base address and slot stride (elements) from an int64 [L] pointer / stride table pair."""
        address = Int64(gmem_scalar(cutlass.Int64, ptrs.toint() + Int64(layer) * 8, 8)[0])
        stride = Int64(gmem_scalar(cutlass.Int64, strides.toint() + Int64(layer) * 8, 8)[0])
        return address, stride

    @cute.jit
    def _request_of(self, active, work, units, total):
        """The selected request of work unit `work` (-1 past the walk's end or at a -1 entry)."""
        request = Int32(-1)
        if work < total:
            request = Int32(gmem_scalar(Int32, active.toint() + Int64(work // units) * 4, 4)[0])
        return request

    @cute.kernel
    def kernel(self, state_ptrs: cute.Pointer, state_strides: cute.Pointer, k_ptrs: cute.Pointer,
               k_strides: cute.Pointer, u_ptrs: cute.Pointer, u_strides: cute.Pointer, g_ptrs: cute.Pointer,
               g_strides: cute.Pointer, conv_ptrs: cute.Pointer, conv_strides: cute.Pointer,
               src_slots: cute.Pointer, dst_slots: cute.Pointer, base: cute.Pointer, prefix_len: cute.Pointer,
               active: cute.Pointer, num_active: cute.Pointer, bank: cute.Pointer, seed: cute.Pointer,
               layers: Int32, batch: Int32, tiled_mma: cute.TiledMma, a_layout: cute.ComposedLayout,
               b_layout: cute.ComposedLayout):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = utils.SmemAllocator()
        sA = smem.allocate_tensor(Float16, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
        sB = smem.allocate_tensor(Float16, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner)
        sA_lo = sA
        if cutlass.const_expr(self.fold_split):
            # FP32 state: the A operand's FP16 lo part (the decode flush's fold_split, GdpStages)
            sA_lo = smem.allocate_tensor(Float16, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
        mbar = smem.allocate_tensor(cutlass.Int64, cute.make_layout(1), byte_alignment=8)
        tmem_holder = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=4)
        units = layers * self.heads
        walk = batch
        if cutlass.const_expr(self.has_num_active):
            walk = Int32(gmem_scalar(Int32, num_active.toint(), 4)[0])
            walk = cutlass.select_(walk > batch, batch, cutlass.select_(walk < 0, Int32(0), walk))
        total = walk * units
        work = bidx
        request = self._request_of(active, work, units, total)
        # TMEM (128 FP32 columns: the accumulator) only for a CTA with work: an empty call allocates nothing
        busy = work < total
        if cutlass.const_expr(not self.has_num_active):
            busy = request >= 0
        if busy:
            if warp_idx == 0:
                cute.arch.alloc_tmem(_TMEM_COLS, tmem_holder.iterator)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(mbar.iterator, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            tmem = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_holder.iterator)
            acc = cute.make_tensor(tmem, tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((DV, DK))).layout)
            phase = Int32(0)
            while work < total:
                if request >= 0:
                    rest = work % units
                    layer = rest // self.heads
                    head = rest - layer * self.heads
                    table = Int64(layer) * Int64(batch) + Int64(request)
                    src = Int32(gmem_scalar(Int32, src_slots.toint() + table * 4, 4)[0])
                    dst = Int32(gmem_scalar(Int32, dst_slots.toint() + table * 4, 4)[0])
                    m = Int32(gmem_scalar(Int32, prefix_len.toint() + Int64(request) * 4, 4)[0])
                    # Skipped (nothing written): a padding slot, or a prefix outside [0, max_prefix] (Mamba-2, GDN)
                    if (src >= self.live_min) & (dst >= self.live_min) & (m >= 0) & (m <= self.max_prefix):
                        ring = (Int32(gmem_scalar(Int32, base.toint() + Int64(request) * 4, 4)[0]),
                                Int32(gmem_scalar(Int32, bank.toint() + Int64(request) * 4, 4)[0]))
                        tables = (state_ptrs, state_strides, k_ptrs, k_strides, u_ptrs, u_strides, g_ptrs, g_strides,
                                  conv_ptrs, conv_strides)
                        phase = self._item(tables, layer, head, src, dst, m, ring, seed, tidx, warp_idx,
                                           (sA, sA_lo, sB), mbar, tiled_mma, acc, phase)
                # Mamba-2's walk ends at the first -1 (a full -1 suffix follows); with num_active, GDN's skips it
                stop = request < 0
                if cutlass.const_expr(self.has_num_active):
                    stop = Boolean(False)
                work = cutlass.select_(stop, total, work + self.grid_ctas)
                request = self._request_of(active, work, units, total)
            if warp_idx == 0:
                cute.arch.relinquish_tmem_alloc_permit()
                cute.arch.dealloc_tmem(tmem, _TMEM_COLS)

    @cute.jit
    def _item(self, tables, layer, head, src, dst, m, ring, seed, tidx, warp_idx, operands, mbar, tiled_mma, acc,
              phase):
        """One (request, layer, head) item: the published state and the head's conv window copy. Returns the
        mbarrier phase for the next item."""
        state_ptrs, state_strides, k_ptrs, k_strides, u_ptrs, u_strides, g_ptrs, g_strides, conv_ptrs, conv_strides \
            = tables
        R, elem = self.ring_slots, _ELEM_BYTES[self.state_dtype]
        sA, sA_lo, sB = operands
        cursor, bank_word = ring
        origin = self._ring_origin(bank_word) if self.banked else self._ring_cursor(cursor)
        state_ptr, state_stride = self._table(state_ptrs, state_strides, layer)
        k_ptr, k_stride = self._table(k_ptrs, k_strides, layer)
        u_ptr, u_stride = self._table(u_ptrs, u_strides, layer)
        g_ptr, g_stride = self._table(g_ptrs, g_strides, layer)
        head_rows = Int64(head) * Int64(R)                              # ring row of (head, slot 0)
        g_row = g_ptr + (Int64(src) * g_stride + head_rows) * 4
        # ---- 1. every load of the item, issued together (one memory round trip after the metadata)
        # the thread's epilogue values: row v, keys k0 .. k0 + 63 (the TMEM drain's layout, _drain_coords)
        v, k0 = self._drain_coords(tiled_mma, tidx)
        offset = (Int64(head) * DV + Int64(v)) * DK + Int64(k0)
        state_src = state_ptr + (Int64(src) * state_stride + offset) * elem
        state_dst = state_ptr + (Int64(dst) * state_stride + offset) * elem
        old = [gload(state_src + Int64(16 * q), 4) for q in range(_DRAIN_KEYS * elem // 16)]
        # K: 16-B chunk c = tid + 128 i (6 per thread) of the 16 entries x 3 rows x 128 keys; U: chunk c = tid + 128 i
        # (3 per thread) of the 16 entries x 3 rows x 64 values, with the g of its entry. Chunks past the m entries load
        # entry 0 (in bounds, an L1 hit after the first) and are staged as zeros (the MMA reads all 48 rows: 0 x NaN
        # would be NaN). Plain loads (ops.gload): a predicated inline-asm load measured 23 % slower on all-request
        # calls when declared side-effecting, and a pure one could move past the barrier.
        k_words, u_words, u_g = [], [], []
        for i in cutlass.range_constexpr(_K_CHUNKS_PER_THREAD):
            chunk = tidx + i * THREADS
            row = chunk // (DK // 8)
            k_slot = self._ring_wrap(origin + cutlass.select_(row < m * NU, row // NU, Int32(0)))
            k_words.append(gload(k_ptr + ((Int64(src) * k_stride + (head_rows + Int64(k_slot)) * (NU * DK)
                                           + Int64((row % NU) * DK + (chunk % (DK // 8)) * 8)) * 2), 4))
        for i in cutlass.range_constexpr(_U_CHUNKS_PER_THREAD):
            chunk = tidx + i * THREADS
            row = chunk // (DV // 8)
            u_slot = self._ring_wrap(origin + cutlass.select_(row < m * NU, row // NU, Int32(0)))
            u_words.append(gload(u_ptr + ((Int64(src) * u_stride + (head_rows + Int64(u_slot)) * (NU * DV)
                                           + Int64((row % NU) * DV + (chunk % (DV // 8)) * 8)) * 2), 4))
            u_g.append(Float32(gmem_scalar(Float32, g_row + Int64(u_slot) * 4, 4)[0]))
        g_last = Float32(gmem_scalar(Float32, g_row + Int64(self._ring_wrap(
            origin + cutlass.select_(m > 0, m - 1, Int32(0)))) * 4, 4)[0])
        conv_ptr, conv_stride = self._table(conv_ptrs, conv_strides, layer)
        conv = self._load_conv_window(conv_ptr, conv_stride, src, dst, cursor + m, head, tidx)
        if m > 0:
            # ---- 2. the fold's operands -> SMEM (the decode flush's, GdpStages._build_d): B = K rows as stored, A =
            # w_s U rounded once to FP16, zeros past row j = 3 m; then the MMA
            zero = Uint32(0)
            for i in cutlass.range_constexpr(_K_CHUNKS_PER_THREAD):
                chunk = tidx + i * THREADS
                row = chunk // (DK // 8)
                sstore(self._operand_address(sB, (chunk % (DK // 8)) * 8, row),
                       [cutlass.select_(row < m * NU, w, zero) for w in k_words[i]])
            for i in cutlass.range_constexpr(_U_CHUNKS_PER_THREAD):
                chunk = tidx + i * THREADS
                row = chunk // (DV // 8)
                raw = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
                for w in cutlass.range_constexpr(4):
                    raw[w] = u_words[i][w]
                weight = cutlass.select_(row < m * NU, ex2_approx((g_last - u_g[i]) * Float32(LOG2E)), Float32(0.0))
                product = cute.recast_tensor(raw, Float16).load().to(Float32) * weight
                hi = cute.make_rmem_tensor(cute.make_layout(8), Float16)
                hi.store(product.to(Float16))
                cute.autovec_copy(hi, self._operand_tensor(sA, (chunk % (DV // 8)) * 8, row))
                if cutlass.const_expr(self.fold_split):
                    lo = cute.make_rmem_tensor(cute.make_layout(8), Float16)
                    lo.store((product - hi.load().to(Float32)).to(Float16))
                    cute.autovec_copy(lo, self._operand_tensor(sA_lo, (chunk % (DV // 8)) * 8, row))
            cute.arch.fence_view_async_shared()          # the operands -> the tensor core's async proxy
            cute.arch.sync_threads()
            if warp_idx == 0:
                mma = _private_copy(tiled_mma)
                tCrA, tCrB = mma.make_fragment_A(sA), mma.make_fragment_B(sB)
                for k_block in cutlass.range_constexpr(_K_ROWS // 16):
                    if k_block * 16 < m * NU:                         # K16 steps past row 3 m add only zeros
                        mma.set(tcgen05.Field.ACCUMULATE, k_block > 0)
                        cute.gemm(mma, acc, tCrA[None, None, k_block, 0], tCrB[None, None, k_block, 0], acc)
                if cutlass.const_expr(self.fold_split):
                    # FP32 state: the second pass, acc += A_lo B (GdpStages._issue_fold_half_lo's role)
                    tCrA_lo = mma.make_fragment_A(sA_lo)
                    mma.set(tcgen05.Field.ACCUMULATE, True)
                    for k_block in cutlass.range_constexpr(_K_ROWS // 16):
                        if k_block * 16 < m * NU:
                            cute.gemm(mma, acc, tCrA_lo[None, None, k_block, 0], tCrB[None, None, k_block, 0], acc)
                with cute.arch.elect_one():
                    tcgen05.commit(mbar.iterator)
            cute.arch.mbarrier_wait(mbar.iterator, phase)
            U.fence_after_sync()           # the MMA's TMEM writes before the drain's tcgen05.ld (as the decode)
            phase = phase ^ 1
            # ---- 3. drain (row v, 64 keys per thread), S_m = exp(g[m-1]) S_0 + acc in FP32, one rounding
            folded = self._drain(tiled_mma, acc, tidx)
            decay = ex2_approx(g_last * Float32(LOG2E))
            old_raw = cute.make_rmem_tensor(cute.make_layout(_DRAIN_KEYS * elem // 4), Uint32)
            for q in cutlass.range_constexpr(len(old)):
                for w in cutlass.range_constexpr(4):
                    old_raw[4 * q + w] = old[q][w]
            state_type = {"float16": Float16, "bfloat16": BFloat16, "float32": Float32}[self.state_dtype]
            new = cute.recast_tensor(old_raw, state_type).load().to(Float32) * decay + folded.load()
            out = cute.make_rmem_tensor(cute.make_layout(_DRAIN_KEYS * elem // 4), Uint32)
            if cutlass.const_expr(self.stochastic_rounding):
                # the decode flush's shared_seed32_keypair_v1 (the fold drain in gdp_stages): one seed word for every
                # value pair, even key rbits[15:0], odd key [31:16]; FP16 uses its 13-bit fields. CuTe has no
                # stochastic-rounding convert: U.pack_f16x2_rs (FlashInfer) / _ptx.pack_bf16x2_rs, as the decode.
                noise = Uint32(gmem_scalar(cutlass.Int64, seed.toint(), 8)[0])
                pack_rs = pack_bf16x2_rs if self.state_dtype == "bfloat16" else U.pack_f16x2_rs
                if cutlass.const_expr(self.state_dtype == "float16"):
                    noise = noise & Uint32(0x1FFF1FFF)
                for w in cutlass.range_constexpr(_DRAIN_KEYS // 2):
                    out[w] = pack_rs(new[2 * w], new[2 * w + 1], noise)
            else:
                cute.recast_tensor(out, state_type).store(new.to(state_type))   # round to nearest (FP32: as is)
            for q in cutlass.range_constexpr(len(old)):
                gstore(state_dst + Int64(16 * q), [out[4 * q + w] for w in range(4)])
            cute.arch.fence_view_async_tmem_op("load")   # the drain's tcgen05.ld complete before the next MMA
        else:
            # m = 0: an exact copy of the source values
            for q in cutlass.range_constexpr(len(old)):
                gstore(state_dst + Int64(16 * q), old[q])
        # ---- 4. the conv window copy: every thread loaded its rows in step 1; this barrier (on every path, also
        # m = 0) orders all of those loads before any thread's stores, so dst == src is safe
        cute.arch.sync_threads()
        for live, target, words in conv:
            if live:
                gstore(target, words)
        # TMEM and SMEM reuse by the next item. CuTe has no tcgen05.fence::{before,after}_thread_sync wrapper:
        # FlashInfer's U.fence_before_sync / U.fence_after_sync.
        U.fence_before_sync()
        cute.arch.sync_threads()
        U.fence_after_sync()
        return phase

    @cute.jit
    def _operand_tensor(self, operand, mn, k):
        """The 8 MN-consecutive FP16 elements (mn .. mn + 7, k) of an operand as a 16-B aligned SMEM tensor."""
        return cute.make_tensor(cute.make_ptr(Float16, self._operand_address(operand, mn, k), cute.AddressSpace.smem,
                                              assumed_align=16), cute.make_layout(8))

    @cute.jit
    def _operand_address(self, operand, mn, k):
        """SMEM byte address of operand element (mn, k) (k = j, the fold's K index) in its UMMA layout (MN-major,
        128-B swizzle): the outer layout's offset, then the swizzle as a byte-address XOR (Swizzle<3,4,3> of the
        1024-B aligned buffer, as GdpStages applies it to its swizzled tiles). A 16-B chunk of 8 MN-consecutive
        elements at an 8-aligned mn stays contiguous under the swizzle."""
        raw = operand.iterator.toint() + operand.layout(((mn, k % 16), 0, k // 16, 0)) * 2
        byte_swizzle = cute.make_composed_layout(cute.make_swizzle(3, 4, 3), 0, cute.make_layout(1 << 18))
        return Int32(byte_swizzle(raw))

    def _drain_atom(self, tiled_mma):
        """The TMEM -> register copy of the 64 x 128 accumulator (CuTe built-in): tcgen05.ld 16x32bx2, x64, one row v
        and 64 adjacent keys per thread (GdpStages._drain_fold_contig's form for the decode's 64 x 64 halves)."""
        fake = tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((DV, DK)))
        epi = cute.zipped_divide(fake, ((DV, DK),))
        return tcgen05.make_tmem_copy(cute.make_copy_atom(tcgen05.Ld16x32bx2Op(tcgen05.Repetition.x64), Float32),
                                      epi[None, 0])

    @cute.jit
    def _drain_coords(self, tiled_mma, tidx):
        """(row v, first key) of the thread's drained values, and the drain's register-side partition."""
        coords = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((DV, DK)))
        tTR_c = self._drain_atom(tiled_mma).get_slice(tidx).partition_D(
            cute.zipped_divide(coords, ((DV, DK),)))[None, None, 0]
        return tTR_c[0]

    @cute.jit
    def _drain(self, tiled_mma, acc, tidx):
        """The thread's 64 accumulator values (FP32), after tcgen05.ld and its wait (_drain_fold_contig's sequence)."""
        copy = self._drain_atom(tiled_mma)
        thr = copy.get_slice(tidx)
        source = thr.partition_S(cute.zipped_divide(acc, ((DV, DK),)))[None, None, 0]
        coords = tiled_mma.get_slice(0).partition_C(cute.make_identity_tensor((DV, DK)))
        tTR_c = thr.partition_D(cute.zipped_divide(coords, ((DV, DK),)))[None, None, 0]
        values = cute.make_rmem_tensor(tTR_c.shape, Float32)
        cute.copy(copy, source, values)
        cute.arch.fence_view_async_tmem_op("load")
        # the 64 values are keys k0 .. k0 + 63 in order (as _write_fold_contig reads the decode's 32)
        return cute.make_tensor(values.iterator, cute.make_layout(_DRAIN_KEYS))

    @cute.jit
    def _load_conv_window(self, conv_ptr, conv_stride, src, dst, position, head, tidx):
        """The thread's share of the head's conv window copy: the conv inputs of positions position + i, i = 0..2
        (rows (position + i) mod R_c of line src, history rows of the source's conv ring), destined for rows i of line
        dst, over the head's 88 16-B chunks of 8 channels per row (264, at most 3 per thread; position >= 0, a
        constant-divisor modulo). Returns [(live, destination address, loaded words)]. Every access to the head's
        channels stays in this CTA, and the item's barrier before the stores orders every thread's loads before any
        thread's stores, so dst == src is safe. Plain global
        loads (ops.gload, from an in-bounds address for every thread), not a predicated inline-asm load: an asm
        without side effects or a memory clobber could legally sink past the barrier."""
        H, R_c = self.heads, self.conv_rows
        channels = C_HEAD * H
        runs = _conv_runs(H)
        per_row = sum(n for _, _, n in runs) // 8                          # 88
        out = []
        for i in cutlass.range_constexpr(-(-3 * per_row // THREADS)):
            index = tidx + i * THREADS
            live = index < 3 * per_row
            index = cutlass.select_(live, index, Int32(0))
            row = index // per_row
            chunk = index - row * per_row
            src_row = Int32(Uint32(position + row) % Uint32(R_c))
            # the chunk's channel: walk the runs (compile-time bounds, a short select chain)
            channel = Int32(0)
            first = 0
            for mult, offset, n in runs:
                inside = (chunk >= first // 8) & (chunk < (first + n) // 8)
                channel = cutlass.select_(inside, Int32(offset) + head * mult + (chunk - first // 8) * 8, channel)
                first += n
            source = conv_ptr + (Int64(src) * conv_stride + Int64(src_row) * channels + Int64(channel)) * 2
            target = conv_ptr + (Int64(dst) * conv_stride + Int64(row) * channels + Int64(channel)) * 2
            out.append((live, target, gload(source, 4)))
        return out


class GdpConvReplayMaterializeTables(NamedTuple):
    """Per-layer base addresses and slot strides (elements) of the pool tensors, int64 [L] each (Mamba-2's
    `*_ptrs` / `*_slot_strides`): checkpoint, K / U / g rings and conv state, in `gdp_conv_replay_materialize`'s
    argument order."""
    state_ptrs: torch.Tensor
    state_slot_strides: torch.Tensor
    k_ring_ptrs: torch.Tensor
    k_ring_slot_strides: torch.Tensor
    u_ring_ptrs: torch.Tensor
    u_ring_slot_strides: torch.Tensor
    g_ring_ptrs: torch.Tensor
    g_ring_slot_strides: torch.Tensor
    conv_state_ptrs: torch.Tensor
    conv_state_slot_strides: torch.Tensor


def _i64_table(values, device):
    # uint64 pointers keep their bit pattern in an int64 tensor (vLLM's _reinterpret_u64_as_i64)
    return torch.tensor([v if v < (1 << 63) else v - (1 << 64) for v in values], dtype=torch.int64, device=device)


def gdp_conv_replay_materialize_tables(states, k_rings, u_rings, g_rings,
                                       conv_states) -> GdpConvReplayMaterializeTables:
    """The pointer / stride tables of `gdp_conv_replay_materialize` from per-layer pool tensors (lists of L tensors,
    the ones gdp_conv_replay takes: state [pool, H, 64, 128] FP16 / BF16 / FP32, k_ring [pool, H, R, 3, 128] FP16,
    u_ring [pool, H, R, 3, 64] FP16, g_ring [pool, H, R] FP32, conv_state [lines, R_c, 704 H] BF16). Every layer must
    have the same H, R, R_c and state dtype, and slot-dense pools (host.is_slot_dense). Build once at load time: the
    tables hold the tensors' addresses, so the tensors must stay allocated (and not move) while the tables are used.
    ValueError on a mismatch."""
    groups = [list(states), list(k_rings), list(u_rings), list(g_rings), list(conv_states)]
    layers = len(groups[0])
    if layers == 0 or any(len(g) != layers for g in groups):
        raise ValueError("one tensor per layer in every list")
    s0, k0, c0 = groups[0][0], groups[1][0], groups[4][0]
    heads, ring = s0.shape[1], k0.shape[2] if k0.dim() == 5 else 0
    if str(s0.dtype).removeprefix("torch.") not in STATE_DTYPES:
        raise ValueError(f"state dtype: one of {STATE_DTYPES}")
    expect = [((heads, DV, DK), s0.dtype), ((heads, ring, NU, DK), torch.float16),
              ((heads, ring, NU, DV), torch.float16), ((heads, ring), torch.float32),
              ((c0.shape[1] if c0.dim() == 3 else 0, C_HEAD * heads), torch.bfloat16)]
    for name, group, (shape, dtype) in zip(("state", "k_ring", "u_ring", "g_ring", "conv_state"), groups, expect):
        for t in group:
            if tuple(t.shape[1:]) != shape or t.dtype != dtype or not t.is_cuda or not is_slot_dense(t) \
                    or t.device != s0.device:
                dims = ", ".join(map(str, shape))
                raise ValueError(f"{name}: every layer must be a slot-dense CUDA {dtype} [*, {dims}]"
                                 f" on one device, got {t.dtype} {tuple(t.shape)} stride {tuple(t.stride())}")
    tables = []
    for group in groups:
        tables += [_i64_table([t.data_ptr() for t in group], s0.device),
                   _i64_table([t.stride(0) for t in group], s0.device)]
    return GdpConvReplayMaterializeTables(*tables)


def _int32_vector(t, name, length=None):
    if t.dtype != torch.int32 or t.dim() != 1 or not t.is_contiguous() or not t.is_cuda \
            or (length is not None and t.shape[0] != length) or t.shape[0] == 0:
        raise ValueError(f"{name} must be a contiguous non-empty CUDA int32 vector"
                         + (f" of {length}" if length is not None else ""))


def gdp_conv_replay_materialize(
    state_ptrs: torch.Tensor,
    state_slot_strides: torch.Tensor,
    k_ring_ptrs: torch.Tensor,
    k_ring_slot_strides: torch.Tensor,
    u_ring_ptrs: torch.Tensor,
    u_ring_slot_strides: torch.Tensor,
    g_ring_ptrs: torch.Tensor,
    g_ring_slot_strides: torch.Tensor,
    conv_state_ptrs: torch.Tensor,
    conv_state_slot_strides: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ring_start: torch.Tensor,
    replay_prefix_len: torch.Tensor,
    active_request_indices: torch.Tensor,
    num_active: torch.Tensor | None = None,
    *,
    num_heads: int,
    ring_slots: int,
    conv_rows: int,
    state_dtype: torch.dtype = torch.float16,
    ring_layout: str = "banked",
    ring_bank: torch.Tensor | None = None,
    null_block_id: int = -1,
    seed: torch.Tensor | None = None,
    stochastic_rounding: bool = True,
    max_ctas: int | None = None,
) -> None:
    """Materialize GDP replay states for prefix caching (the gdp_conv_replay counterpart of FlashInfer's Mamba-2
    `flashinfer.mamba.replayssm_materialize` and GDN `gdn_prefix_materialize`). For every request b selected by
    `active_request_indices`, every layer l and head h, it publishes into pool slot dst_slots[l, b] of the layer's
    pools:
      - the state after the first m = replay_prefix_len[b] history entries of source slot src_slots[l, b]: its
        checkpoint replayed through those entries, S_m = exp(g[m-1]) S_0 + sum_{s<m} exp(g[m-1] - g[s]) K_s^T U_s
        (the decode flush's fold with m entries);
      - the conv window copy: the conv inputs of the 3 positions before that point, copied out of the source's conv
        ring into rows 0..2 of the destination conv line (gdp_conv_replay's "fresh after prefill" form). These are 3
        history rows gdp_conv_replay already wrote; nothing is computed. vLLM's generic conv snapshot cannot read the
        op's token-major conv ring, so the materializer owns it.
    A request that then starts from the destination with all-zero trackers (ring_start = hist_len = ring_bank = 0)
    continues exactly there. Sources (checkpoint, rings, conv rows) are only read; trackers are not touched.

    Tables (int64 [L]; `gdp_conv_replay_materialize_tables` builds them from per-layer tensors): base address and slot
    (dim-0) stride in elements of each layer's state [pool, H, 64, 128] (FP16 / BF16 / FP32), K ring
    [pool, H, R, 3, 128] FP16, U ring [pool, H, R, 3, 64] FP16, g ring [pool, H, R] FP32 and conv state
    [lines, R_c, 704 H] BF16. All layers share H, R, R_c and the state dtype. 16-B aligned bases and strides.

    Metadata (CUDA int32, contiguous):
      src_slots, dst_slots   [L, B], as Mamba-2's (GDN's [B] is the L = 1 case): source and destination pool slot per
                             layer and request (conv lines use the same ids).
      ring_start             [B]: the request's ring cursor after the step's tracker commit, the value vLLM passes as
                             Mamba-2's ring_start (GDN: cache_base). canonical: GDP's `base` tracker, history entry j at
                             ring slot (ring_start + j) mod R; the same cursor positions the conv ring (rows mod R_c),
                             so it is the unreduced tracker in [0, M), M = base_modulus(R, R_c) (= R whenever R_c
                             divides R, e.g. T8 24 / 12 and T4 16 / 8). banked: GDP's `base` tracker, which positions
                             the conv ring only; the history is at slot S ring_bank + j.
      replay_prefix_len      [B]: m, as Mamba-2's (GDN: count): 0 <= m <= the source's hist_len (<= 16). 0 copies the
                             checkpoint exactly.
      active_request_indices [B], as Mamba-2's and GDN's: the selected request indices (each < B, each once, any
                             order), then -1 entries.
      num_active             optional CUDA int32 [1], GDN's device scalar: the number of selected entries (at least the
                             live ones; clamped to B). Given: the walk covers the first num_active entries and skips
                             -1 entries (GDN's contract). None: the walk ends at the first -1 (Mamba-2's contract, a
                             full -1 suffix). Either way a call that selects nothing costs one launch whose CTAs exit
                             at once.
      ring_bank              [B], banked only: the request's post-commit bank word (history entry j at slot
                             S ring_bank + j, S = R / 2).
    Skipped rows (nothing written, no error; Mamba-2's and GDN's rule): a (request, layer) with src or dst
    <= null_block_id (the package's padding rule, gdp_conv_replay's null_block_id; Mamba-2 skips == pad_slot_id, GDN
    negative slots), and a request with m < 0 or m > min(16, R) (canonical) / min(16, R / 2) (banked), the longest
    history the ring holds (Mamba-2: count > max_window, GDN: count > 16). m <= the source's hist_len cannot be
    checked on the device and is the caller's contract (a larger m within those bounds publishes an unspecified
    state).

    Use the trackers that match the source's rings and checkpoint: after the step's tracker commit (op.py step 6),
    or before the step; never between a flush step's kernels and its commit. The conv window (positions
    ring_start + m + i, i = 0..2) must still be in the source's conv ring (its last R_c positions); after the step that
    appended them this holds for every m > hist_len - accepted (R_c >= T + 2), the block boundaries vLLM publishes.
    Destinations must differ from every source slot of the call and from each other, except an in-place publish
    (dst == src): valid only with m == the source's post-commit hist_len, the whole history (the contract vLLM's align
    lifecycle has for Mamba-2), after which the caller zeroes the slot's trackers. With m < hist_len the entries
    m..hist_len-1 would be lost: g is cumulative from the old checkpoint, the banked origin is unchanged, and conv rows
    0..2, which may be live ring rows, are overwritten.

    Rounding: gdp_conv_replay's checkpoint-fold options, with the same names and scheme. stochastic_rounding=True
    (default, as gdp_conv_replay) rounds the published FP16 / BF16 state stochastically with the 32 low bits of `seed`
    (CUDA int64 [1], required then; a fresh value per call, e.g. the step's gdp_conv_replay seed), scheme
    shared_seed32_keypair_v1: the same bits for every value, the even key of a pair takes the low half-word, the odd key
    the high one (FP16: bits 0-12 and 16-28; BF16: all 32). False: round to nearest, seed ignored. An FP32 state is
    never rounded (seed ignored); m = 0 copies exactly.

    Fold: tcgen05 MMAs of FP16 operands, K as stored and w_s U rounded once to FP16 (an FP32 state adds the FP16 lo
    part, a second pass), the decode flush's operands, with FP32 accumulation, then exp(g[m-1]) S_0 + that in FP32 and
    one rounding. The published state is not bit-identical to the checkpoint a decode flush at the same position stores
    (the decode fold splits the keys into halves with A in TMEM, another accumulation order); both are within the
    package's checkpoint-fold tolerance of the FP64 replay.

    Options (compile-time; one build per combination): num_heads (H), ring_slots (R), conv_rows (R_c), state_dtype,
    ring_layout ("banked" / "canonical"), null_block_id (>= -1; vLLM passes NULL_BLOCK_ID = 0), stochastic_rounding,
    whether num_active is given, max_ctas (the grid; default one CTA per SM: 148 on a B200; any grid computes every
    selected item). The grid is independent of B, L and H, so it is not a recompile trigger. One CTA per SM by default
    because every CTA of a kernel that can allocate TMEM costs launch time even if it exits at once (B200: a 592-CTA
    launch of a kernel with a never-taken TMEM allocation takes 3.7 us against 1.25 us without one); a larger grid (up
    to 4 per SM: a build with a register bound for 4 resident CTAs) raises the throughput of calls that publish many
    requests.

    Graph capture: no host sync, no allocation (the grid depends on max_ctas and the device only). Warm up (compile)
    before capture. Device-side values are not checked (out-of-range slots or bank words are undefined behaviour).
    """
    if ring_layout not in RING_LAYOUTS:
        raise ValueError(f"ring_layout: one of {RING_LAYOUTS}")
    dtype_name = str(state_dtype).removeprefix("torch.")
    if dtype_name not in STATE_DTYPES:
        raise ValueError(f"state_dtype: one of {STATE_DTYPES}")
    banked = ring_layout == "banked"
    heads, ring, conv_rows = int(num_heads), int(ring_slots), int(conv_rows)
    if heads < 1 or ring < 2 or (banked and ring % 2) or conv_rows < 3:
        raise ValueError("num_heads >= 1, ring_slots >= 2 (banked: even), conv_rows >= 3")
    if isinstance(null_block_id, bool) or not isinstance(null_block_id, int) or null_block_id < -1:
        raise ValueError("null_block_id: an int >= -1")
    tables = [state_ptrs, state_slot_strides, k_ring_ptrs, k_ring_slot_strides, u_ring_ptrs, u_ring_slot_strides,
              g_ring_ptrs, g_ring_slot_strides, conv_state_ptrs, conv_state_slot_strides]
    layers = state_ptrs.shape[0] if isinstance(state_ptrs, torch.Tensor) and state_ptrs.dim() == 1 else 0
    for t in tables:
        if not isinstance(t, torch.Tensor) or t.dtype != torch.int64 or tuple(t.shape) != (layers,) \
                or not t.is_cuda or layers == 0:
            raise ValueError("pointer / stride tables (conv state included): CUDA int64 [L] each, L >= 1")
    device = state_ptrs.device
    if not isinstance(ring_start, torch.Tensor):
        raise ValueError("ring_start must be a contiguous non-empty CUDA int32 vector")
    batch = ring_start.shape[0] if ring_start.dim() == 1 else 0
    _int32_vector(ring_start, "ring_start")
    _int32_vector(replay_prefix_len, "replay_prefix_len", batch)
    _int32_vector(active_request_indices, "active_request_indices", batch)
    if num_active is not None:
        _int32_vector(num_active, "num_active", 1)
    for t, name in ((src_slots, "src_slots"), (dst_slots, "dst_slots")):
        if t.dtype != torch.int32 or tuple(t.shape) != (layers, batch) or not t.is_contiguous() or not t.is_cuda:
            raise ValueError(f"{name} must be a contiguous CUDA int32 [L, B] = [{layers}, {batch}] tensor")
    if banked:
        if ring_bank is None:
            raise ValueError("ring_layout='banked': ring_bank (int32 [B]) is required")
        _int32_vector(ring_bank, "ring_bank", batch)
    elif ring_bank is not None:
        raise ValueError("ring_bank is for ring_layout='banked' only")
    stochastic = bool(stochastic_rounding) and dtype_name != "float32"
    if stochastic and (seed is None or seed.dtype != torch.int64 or tuple(seed.shape) != (1,) or not seed.is_cuda):
        raise ValueError("stochastic_rounding with an FP16 / BF16 state: seed must be a CUDA int64 [1] tensor "
                         "(gdp_conv_replay's seed; stochastic_rounding=False rounds to nearest)")
    metadata = [src_slots, dst_slots, ring_start, replay_prefix_len, active_request_indices] \
        + ([num_active] if num_active is not None else []) + ([ring_bank] if banked else []) \
        + ([seed] if stochastic else [])
    if any(t.device != device for t in tables + metadata):
        raise ValueError("all tensors must share one CUDA device")
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((10, 0), (10, 3)):
        raise ValueError("B200/B300 required")
    sms = torch.cuda.get_device_properties(device).multi_processor_count     # default: one CTA per SM (see max_ctas)
    # The grid does not depend on B, L or H (grid-strided: any grid computes every item), so one compile serves every
    # batch size; CTAs past the work exit at once.
    grid = max(1, int(max_ctas) if max_ctas else sms)
    ctas_per_sm = SLOTS_PER_SM if grid > sms else 1
    key = (capability, heads, ring, ring_layout, dtype_name, conv_rows, null_block_id, stochastic,
           num_active is not None, grid, ctas_per_sm)
    args = _args(tables, src_slots, dst_slots, ring_start, replay_prefix_len, active_request_indices,
                 num_active if num_active is not None else ring_start, ring_bank if banked else ring_start,
                 seed if stochastic else ring_start)
    if key not in _COMPILED:
        kernel = MaterializeKernel(heads=heads, ring_slots=ring, ring_layout=ring_layout, state_dtype=dtype_name,
                                   conv_rows=conv_rows, null_block_id=null_block_id, stochastic_rounding=stochastic,
                                   has_num_active=num_active is not None, grid_ctas=grid, ctas_per_sm=ctas_per_sm)
        _COMPILED[key] = cute.compile[cute.GPUArch(compile_arch(capability))](
            kernel, *args, Int32(layers), Int32(batch), stream_of(device))
    _COMPILED[key](*args, Int32(layers), Int32(batch), stream_of(device))


def _args(tables, src, dst, ring_start, prefix, active, num_active, bank, seed):
    """Kernel pointers. Unused ones (num_active without the scalar, bank for canonical rings, seed without stochastic
    rounding) take ring_start's address and are never read."""
    p = lambda t, dt, align: make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)  # noqa: E731
    return (*(p(t, cutlass.Int64, 8) for t in tables), p(src, Int32, 4), p(dst, Int32, 4), p(ring_start, Int32, 4),
            p(prefix, Int32, 4), p(active, Int32, 4), p(num_active, Int32, 4), p(bank, Int32, 4),
            p(seed, cutlass.Int64 if seed.dtype == torch.int64 else Int32, seed.element_size()))
