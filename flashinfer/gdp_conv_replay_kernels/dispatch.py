# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which kernels `gdp_conv_replay` runs for a (T, B, H): one set of tables per GPU architecture.

`device_arch` picks the tables: compute capability 10.3 (B300) runs the sm_103 tables, every other device (B200,
unknown devices, no device) the sm_100 ones.

`select_kernels` returns a Plan: the fused conv + GDP kernel (fused.py) with a knob set, or the separate conv -> GDP
pair with the conv and GDP options of a row. Every table is keyed by B * H items per T. Each kind of table has a part
shared by every H and per-(T, H) entries for the tuned head counts (TUNED_HEADS = 10, 20, 40, 80) where that H
differs; a per-H entry takes precedence at its items. Other head counts use the nearest tuned H on a log scale
(`tuned_heads`), with items still B * H of the real H.

- Fused or separate (fused=None): FUSED_MULTI_WAVE_ITEMS_BY_H[arch][T][H] ((lo, hi, fused), ...), else the shared
  FUSED_MULTI_WAVE_ITEMS_BY_ARCH[arch][T] ((lo, hi), ...: fused there, separate elsewhere).
- Fused knob sets: FUSED_MULTI_WAVE_KNOBS_BY_H[arch][T][H], then the shared FUSED_MULTI_WAVE_KNOBS_BY_ARCH[arch][T]
  ((lo, hi, knobs), ...; the shared ranges cover every item count, so fused=True runs at any T and batch).
- Separate rows: PORTFOLIOS_BY_H[arch][T][H] ((first item, Row), ...), then the shared PORTFOLIOS[arch][T] (Rows
  covering every item count, so fused=False runs at any T and batch).
- A ring layout listed in FUSED_MULTI_WAVE_*_LAYOUT replaces an architecture's fused entries of a T, shared and per-H
  (B200 T8 with the canonical layout).

The tables come from the latest per-H retune on a 148-SM B200 and a 148-SM B300 (README, "Tuning setup and design
notes"). A range that reaches the largest tuned cell is open-ended. Separate rows and knob ranges at items the default
dispatch does not run them serve forced fused=False / fused=True calls, untimed there. Options and knob sets are speed
choices with the same values, except where the conv's channels per thread change (mw_conv_engine="regs" or a separate
conv at vec 4 where the default is 8): there K / Q can differ by at most 1 ulp.

The GDP and fused kernels derive their launch shape from B * H and the resident CTA slots (gdp_nc.host): one item per
CTA up to one wave, CLC claiming above; history loads before the PDL wait up to 2 waves; EVICT_FIRST from 2 to 18
waves (gdp.EVICT_FIRST_WAVES).

The SiLU form is the caller's numerics choice, not a dispatch output: select_kernels takes no SiLU argument and every
kernel it selects computes the form the caller passed.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import torch

# The conv's code-size options (conv.DIET_OPTIONS) used by the conv sets below.
DIET = ("hoist", "wrap_addr", "unsigned_mod", "state_from_window")
_DIET_NO_UMOD = ("hoist", "wrap_addr", "state_from_window")        # DIET without unsigned_mod

# Conv-state ring rows per T (any R_c >= T + 2 works; these are the sizes the tables were tuned with).
CONV_STATE_ROWS = {1: 4, 2: 4, 3: 8, 4: 8, 5: 8, 6: 8, 7: 12, 8: 12}

# The head counts with their own table entries; other head counts use the nearest one (tuned_heads).
TUNED_HEADS = (10, 20, 40, 80)

# GDP option sets (gdp.run_gdp): the column inverse with its packed preparation, EVICT_FIRST (acts only at
# 2-18 waves) and the W0 inverse select diet. Every set computes the same values; they differ in speed.
_GDP_NONE = {}                                                  # column inverse off
_GDP_CI = dict(column_inverse=True, inverse_packed=True)          # column inverse
_GDP_CIE = dict(_GDP_CI, evict_first=True)                        # + EVICT_FIRST (acts at (2, 18] waves)
_GDP_CI_SD = dict(_GDP_CI, inverse_select_diet=True)
_GDP_CIE_SD = dict(_GDP_CIE, inverse_select_diet=True)


@dataclass(frozen=True)
class Row:
    max_items: int                            # B * H <= max_items
    conv: dict = field(default_factory=dict)  # run_conv keywords
    gdp: dict = field(default_factory=dict)   # run_gdp options


_UNBOUNDED = 1 << 30

# Separate-row conv option sets (conv.run_conv keywords; {} = every option off). Names used in the tables:
# SMALL: taps before the PDL wait + shape constants + diet + L2 store policy.
_CONV_SMALL_TUNED = dict(taps_early=True, shape_const=True, diet=DIET, l2so=True)
# SMALL_V4: SMALL at 4 channels per thread also above conv.SMALL_ITEMS (640 items), where the default is 8.
_CONV_SMALL_V4 = dict(_CONV_SMALL_TUNED, vec=4)
# SMALL_LA: SMALL + L2 prefetch of the conv inputs 296 items (2 x 148 SMs) ahead.
_CONV_SMALL_LA = dict(_CONV_SMALL_TUNED, lookahead=296)
# NT: normal L2 policy on the conv-state loads + taps before the PDL wait; SD: shape constants + diet; NTSD: both.
_CONV_NT = dict(l2state="normal", taps_early=True)
_CONV_SD = dict(shape_const=True, diet=DIET)
_CONV_NTSD = dict(_CONV_NT, **_CONV_SD)
# MID: SMEM staging, normal L2 state loads, no L2 prefetch, shape constants, diet, L2 store policy; MIDT: MID + taps
# before the PDL wait.
_CONV_MID = dict(stage="smem", l2state="normal", shape_const=True, lookahead=0, diet=DIET, l2so=True)
_CONV_MIDT = dict(_CONV_MID, taps_early=True)
# SN: SMEM staging + normal L2 state loads + L2 store policy.
_SMEM_SN = dict(stage="smem", l2state="normal", l2so=True)
# REGS: register staging, normal L2 state loads; TEF: the conv-state tap loads with an L2 evict_first policy.
_CONV_REGS = dict(shape_const=True, stage="regs", l2state="normal", l2so=True)
_CONV_TEF = dict(shape_const=True, l2so=True, taps_ef=True)

# ---- Fused-kernel knob sets (fused.FusedConvGdpKernel.KNOBS). Every set computes the same values as the defaults,
# except with the register conv (mw_conv_engine="regs": R, RM and some norm-on knob deltas; 4 channels per lane),
# where K / Q can differ by at most 1 ulp.
# G: the first item's raw-X / weight TMAs early + the gate inputs in one round trip; H: G + no history loads
# before the PDL wait; HM: H + the gate tables on math warp 2; R: H + the register conv; RM: R + HM's tables;
# GK1: G + math warp 2 stages the first item's pre-wait old K.
_MW_G = dict(mw_gate_prefetch=True, mw_first_early=2)
_MW_H = dict(_MW_G, mw_history_waves=0)
_MW_HM = dict(_MW_H, mw_math_tables=True)
_MW_R = dict(_MW_H, mw_conv_engine="regs")
_MW_RM = dict(_MW_R, mw_math_tables=True)
_MW_GK1 = dict(_MW_G, mw_history_math_warps=True)   # G + math warp 2 stages the first item's pre-wait old K
# SD: the W0 inverse select diet.
_SD = dict(mw_inverse_select_diet=True)
# CS, the latency stack: next-item conv-prefix L2 prefetch, K-ring TMA after inverse_ready, V conv stores without
# the valid_len mask, a literal non-flush U padding copy, the 32-lane x 6-channel V conv, the Q / K weight lane tile.
_CS = dict(mw_prefix_l2_prefetch=True, mw_k_after_inverse=True, mw_v_maskless=True, mw_u_pad_literal=True, mw_v6=True,
           mw_weight_lane_tile=True)
# Hsc = H + SD + CS, Hc = H + CS.
_MW_HSC = _MW_H | _SD | _CS
_MW_HC = _MW_H | _CS
# Single-knob modifiers: K = K / Q conv token loop fully unrolled, PP0 = K / Q ping-pong off.
_K = dict(mw_kq_unroll=True)
_PP0 = dict(mw_kq_pingpong=False)

# ======================================================================================================== B200
# B200 (sm_100): separate rows shared by every H (B * H <= max_items).
_B200_SEP_T1 = (
    Row(36, _CONV_NT, _GDP_CIE),
    Row(64, _CONV_NTSD, _GDP_CIE),
    Row(239, _CONV_NT, _GDP_CIE),
    Row(760, _CONV_NT, _GDP_CIE_SD),
    Row(840, _CONV_TEF, _GDP_CIE_SD),
    Row(920, _CONV_NT, _GDP_CIE_SD),
    Row(1000, _CONV_SMALL_V4, _GDP_CIE_SD),
    Row(1120, _CONV_NT, _GDP_CIE_SD),
    Row(5040, _CONV_MIDT, _GDP_CIE_SD),
    Row(5120, _CONV_MID, _GDP_CIE_SD),
    Row(10240, _CONV_TEF, _GDP_CIE_SD),
    Row(12800, dict(l2so=True, l2state="normal", shape_const=True), _GDP_CIE_SD),
    Row(15360, dict(_CONV_SMALL_TUNED, diet=("hoist",), l2state="normal"), dict(column_inverse=True)),
    Row(25600, dict(_CONV_SMALL_TUNED, diet=("hoist",), l2state="normal"), dict(column_inverse=True,
        inverse_select_diet=True)),
    Row(35840, dict(_CONV_SD, diet=("hoist",), l2so=True, l2state="normal"), dict(column_inverse=True)),
    Row(_UNBOUNDED, dict(_CONV_SD, diet=("hoist",), l2so=True, l2state="normal"), _GDP_CIE_SD),
)
_B200_SEP_T2 = (
    Row(36, _CONV_MID, _GDP_CIE),
    Row(64, _CONV_NT, _GDP_CIE),
    Row(399, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(619, _CONV_NT, _GDP_CIE),
    Row(680, dict(l2so=True, l2state="normal", shape_const=True), _GDP_CIE),
    Row(760, _CONV_SMALL_TUNED, _GDP_NONE),
    Row(840, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(919, _CONV_SMALL_LA, _GDP_CIE),
    Row(1000, _CONV_NT, _GDP_CIE_SD),
    Row(1080, _CONV_SMALL_LA, _GDP_CIE),
    Row(1159, _CONV_NT, _GDP_CIE),
    Row(5040, _CONV_MIDT, _GDP_CIE_SD),
    Row(7680, _CONV_MID, _GDP_CIE_SD),
    Row(8960, _CONV_TEF, _GDP_CIE),
    Row(12800, dict(_CONV_SMALL_TUNED, diet=("hoist", "unsigned_mod", "state_from_window"), lookahead=0,
        stage="smem"), _GDP_CIE_SD),
    Row(17920, dict(_CONV_SMALL_TUNED, diet=("hoist", "unsigned_mod", "state_from_window"), lookahead=0,
        stage="smem"), _GDP_CIE),
    Row(25600, dict(_CONV_MIDT, lookahead=592), _GDP_CIE_SD),
    Row(35840, dict(_CONV_SMALL_LA, stage="smem"), _GDP_CIE),
    Row(_UNBOUNDED, dict(_CONV_MIDT, diet=("hoist", "unsigned_mod", "state_from_window"), lookahead=592), _GDP_CIE),
)
_B200_SEP_T3 = (
    Row(36, _CONV_NT, _GDP_CIE),
    Row(64, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(119, _CONV_TEF, _GDP_CIE),
    Row(560, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(640, _CONV_TEF, _GDP_CIE),
    Row(759, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(839, _CONV_SMALL_LA, _GDP_CIE),
    Row(960, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(1440, dict(_CONV_MIDT, group=4), _GDP_CIE),
    Row(6080, dict(_CONV_MIDT, group=1), _GDP_CIE_SD),
    Row(8960, dict(_CONV_MIDT, group=1), _GDP_CIE),
    Row(10240, dict(_CONV_SMALL_TUNED, group=1, lookahead=0, stage="smem"), _GDP_CIE_SD),
    Row(13440, dict(_CONV_MIDT, diet=_DIET_NO_UMOD, group=1, lookahead=148), _GDP_CIE_SD),
    Row(20480, dict(_CONV_MIDT, group=1), _GDP_CIE_SD),
    Row(_UNBOUNDED, dict(_CONV_MIDT, diet=_DIET_NO_UMOD, group=1, lookahead=148), _GDP_CIE_SD),
)
_B200_SEP_T4 = (
    Row(63, _CONV_NT, _GDP_CIE),
    Row(119, dict(l2so=True, l2state="normal", shape_const=True), _GDP_CIE),
    Row(399, _CONV_NT, _GDP_CIE),
    Row(519, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(579, _CONV_SMALL_LA, _GDP_CIE),
    Row(619, _CONV_NT, _GDP_CIE),
    Row(759, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(839, _CONV_MIDT, _GDP_CIE),
    Row(960, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(1040, dict(_CONV_MIDT, group=4), _GDP_CIE),
    Row(2560, dict(_CONV_SMALL_TUNED, group=4, lookahead=0, stage="smem"), _GDP_CIE_SD),
    Row(4480, dict(_CONV_MIDT, group=4), _GDP_CIE),
    Row(5760, dict(_CONV_SMALL_TUNED, group=4, lookahead=0, stage="smem"), _GDP_CIE_SD),
    Row(12800, dict(_CONV_MIDT, group=4), _GDP_CIE_SD),
    Row(15360, _CONV_SMALL_LA, _GDP_CIE_SD),
    Row(_UNBOUNDED, dict(_CONV_SMALL_TUNED, group=4, lookahead=0, stage="smem"), _GDP_CIE_SD),
)
_B200_SEP_T5 = (
    Row(36, _CONV_SMALL_TUNED, _GDP_CI),
    Row(64, _CONV_SD, _GDP_CI),
    Row(120, _CONV_NTSD, _GDP_CI),
    Row(720, _CONV_SMALL_TUNED, _GDP_CI),
    Row(1040, _CONV_MIDT, _GDP_CI_SD),
    Row(6080, dict(_CONV_SMALL_TUNED, group=4, lookahead=0, stage="smem"), _GDP_CIE_SD),
    Row(6240, _CONV_MID, _GDP_CIE_SD),
    Row(8960, dict(_CONV_MID, diet=_DIET_NO_UMOD), _GDP_CIE_SD),
    Row(10240, _CONV_MID, _GDP_CIE_SD),
    Row(12160, _SMEM_SN, _GDP_CIE_SD),
    Row(_UNBOUNDED, dict(_CONV_SMALL_TUNED, group=4, lookahead=0, stage="smem"), _GDP_CIE_SD),
)
_B200_SEP_T6 = (
    Row(759, _CONV_SMALL_TUNED, _GDP_CI),
    Row(1000, _CONV_MIDT, _GDP_CI),
    Row(1080, _CONV_MID, _GDP_CI),
    Row(1159, _CONV_MIDT, _GDP_CI),
    Row(4200, _CONV_MIDT, _GDP_CIE_SD),
    Row(5040, _CONV_MIDT, _GDP_CIE),
    Row(10240, _CONV_MID, _GDP_CIE_SD),
    Row(12799, _SMEM_SN, _GDP_CIE_SD),
    Row(25599, _CONV_MID, _GDP_CI_SD),
    Row(_UNBOUNDED, _SMEM_SN, _GDP_CI_SD),
)
_B200_SEP_T7 = (
    Row(64, _CONV_NTSD, _GDP_CI),
    Row(759, _CONV_SMALL_TUNED, _GDP_CI),
    Row(919, _CONV_MIDT, _GDP_CI),
    Row(1760, _CONV_SMALL_V4, _GDP_CIE_SD),
    Row(3200, dict(_CONV_SMALL_TUNED, group=1, lookahead=0, stage="smem"), _GDP_CIE_SD),
    Row(4200, dict(_SMEM_SN, diet=DIET, group=1, lookahead=0, taps_early=True), _GDP_CIE_SD),
    Row(6239, _CONV_SMALL_LA, _GDP_CIE_SD),
    Row(8959, _CONV_SMALL_LA, _GDP_CIE),
    Row(_UNBOUNDED, _CONV_SMALL_TUNED, _GDP_CIE),
)
_B200_SEP_T8 = (
    Row(63, _CONV_SD, _GDP_NONE),
    Row(120, _CONV_TEF, _GDP_NONE),
    Row(579, _CONV_SMALL_TUNED, _GDP_NONE),
    Row(619, _CONV_NTSD, _GDP_NONE),
    Row(679, _CONV_SMALL_TUNED, _GDP_NONE),
    Row(720, _CONV_SMALL_V4, _GDP_NONE),
    Row(840, _CONV_MIDT, _GDP_CIE_SD),
    Row(920, _CONV_NTSD, _GDP_CIE_SD),
    Row(5280, _CONV_MIDT, _GDP_CIE_SD),
    Row(_UNBOUNDED, _CONV_MID, _GDP_CIE_SD),
)
_B200_SEPARATE = {1: _B200_SEP_T1, 2: _B200_SEP_T2, 3: _B200_SEP_T3, 4: _B200_SEP_T4, 5: _B200_SEP_T5,
    6: _B200_SEP_T6, 7: _B200_SEP_T7, 8: _B200_SEP_T8}
# T -> H -> ((first item, Row), ...): an H's own rows, ahead of the shared ones at their items (an override
# covers part of the item axis, so it carries its first item).
_B200_SEPARATE_BY_H = {
    3: {
        80: (
            (1201, Row(1440, dict(_CONV_MIDT, group=1), _GDP_CIE_SD)),
            (5761, Row(6080, dict(_CONV_MIDT, group=1), _GDP_CIE)),
            (7681, Row(12800, dict(_CONV_SMALL_TUNED, group=1, lookahead=0, stage="smem"), _GDP_CIE_SD)),
            (12801, Row(13440, dict(_CONV_MIDT, group=1), _GDP_CIE_SD)),
            (26881, Row(30720, dict(_CONV_MIDT, group=1), _GDP_CIE_SD)),
        ),
        40: (
            (1441, Row(2560, dict(_CONV_MIDT, group=4), _GDP_CIE)),
            (17281, Row(20480, dict(_CONV_MIDT, diet=_DIET_NO_UMOD, group=1, lookahead=148), _GDP_CIE_SD)),
        ),
        20: (
            (1441, Row(1600, _CONV_SMALL_TUNED, _GDP_CIE_SD)),
            (6081, Row(7680, dict(_CONV_SMALL_TUNED, group=1, stage="smem"), _GDP_CIE_SD)),
            (7681, Row(20480, dict(_CONV_MIDT, diet=_DIET_NO_UMOD, group=1, lookahead=148), _GDP_CIE_SD)),
        ),
        10: (
            (1281, Row(1320, _CONV_MIDT, _GDP_CIE_SD)),
            (1321, Row(1360, _CONV_SMALL_TUNED, _GDP_CIE_SD)),
            (1361, Row(1440, dict(_CONV_SMALL_TUNED, group=4, lookahead=0, stage="smem"), _GDP_CIE_SD)),
            (6081, Row(_UNBOUNDED, dict(_CONV_MIDT, group=1), _GDP_CIE_SD)),
        ),
    },
    4: {
        80: (
            (1201, Row(1760, _CONV_MIDT, _GDP_CIE)),
            (1761, Row(2080, dict(_CONV_MIDT, group=4), _GDP_CIE_SD)),
            (2081, Row(2560, dict(_CONV_MIDT, group=4), _GDP_CIE)),
            (4481, Row(15360, dict(_CONV_MIDT, group=4), _GDP_CIE_SD)),
        ),
        40: (
            (1201, Row(2560, dict(_CONV_MIDT, group=4), _GDP_CIE)),
            (3841, Row(4480, dict(_CONV_SMALL_TUNED, group=4, lookahead=0, stage="smem"), _GDP_CIE_SD)),
            (5121, Row(5760, dict(_CONV_MIDT, group=4), _GDP_CIE_SD)),
        ),
        20: (
            (5761, Row(7680, _CONV_MID, _GDP_CIE_SD)),
            (7681, Row(8959, _CONV_TEF, _GDP_CIE)),
            (8960, Row(10240, _CONV_SMALL_TUNED, _GDP_CIE)),
            (10241, Row(12799, dict(l2so=True, l2state="normal", shape_const=True), _GDP_CIE_SD)),
            (12800, Row(12800, _CONV_SMALL_LA, _GDP_CIE_SD)),
        ),
        10: (
            (2561, Row(4160, dict(_CONV_SMALL_TUNED, group=4, lookahead=0, stage="smem"), _GDP_CIE_SD)),
            (4161, Row(4320, _CONV_MIDT, _GDP_CIE)),
            (4321, Row(15360, dict(_CONV_SMALL_TUNED, group=4, lookahead=0, stage="smem"), _GDP_CIE_SD)),
        ),
    },
    5: {
        80: (
            (1761, Row(1840, _CONV_MIDT, _GDP_CIE_SD)),
            (2561, Row(5760, _CONV_MID, _GDP_CIE_SD)),
            (5761, Row(6240, dict(_CONV_MID, diet=_DIET_NO_UMOD), _GDP_CIE_SD)),
            (10241, Row(12160, _CONV_MID, _GDP_CIE_SD)),
        ),
        40: (
            (1241, Row(1280, _CONV_MIDT, _GDP_CIE_SD)),
            (5121, Row(6080, _CONV_MID, _GDP_CIE_SD)),
        ),
        10: (
            (2561, Row(2880, dict(_CONV_MID, diet=_DIET_NO_UMOD), _GDP_CIE_SD)),
            (6081, Row(12160, dict(_CONV_SMALL_TUNED, group=4, lookahead=0, stage="smem"), _GDP_CIE_SD)),
        ),
    },
    7: {
        80: (
            (2241, Row(2560, dict(_SMEM_SN, diet=DIET, group=1, lookahead=0, taps_early=True), _GDP_CIE_SD)),
        ),
    },
}
# B200 (sm_100): fused item ranges shared by every H, T -> ((lo, hi), ...).
_B200_FUSED_ITEMS = {
    1: ((1, _UNBOUNDED),),
    2: ((1, _UNBOUNDED),),
    3: ((1, 1200),),
    4: ((1, 1200), (15361, _UNBOUNDED)),
    5: ((1, 1200), (12161, _UNBOUNDED)),
    6: ((1, _UNBOUNDED),),
    7: ((1, 2240), (2881, _UNBOUNDED)),
    8: ((1, _UNBOUNDED),),
}
# T -> H -> ((lo, hi, fused), ...): an H's own fused / separate decision at those items.
_B200_FUSED_ITEMS_BY_H = {
    1: {
        80: ((5121, 10240, False), (15361, _UNBOUNDED, False)),
    },
    2: {
        80: ((10241, 10880, False),),
    },
    3: {
        20: ((601, 640, False), (1121, 1200, False), (1441, 1600, True)),
        10: ((561, 640, False), (961, 1200, False), (1281, 1360, True)),
    },
    4: {
        80: ((1201, 1760, True),),
        40: ((12801, 15360, True),),
        20: ((1121, 1200, False), (6401, 15360, True)),
        10: ((961, _UNBOUNDED, False),),
    },
    5: {
        80: ((1281, 1760, True), (2001, 2080, True)),
        40: ((1201, 1240, True), (1281, 1600, True), (5121, 8000, True), (10241, 12160, True)),
        20: ((1121, 1200, False), (6081, 12160, True)),
        10: ((1041, _UNBOUNDED, False),),
    },
    7: {
        80: ((2561, 2880, True),),
        20: ((1761, 2240, False), (2561, 2880, True)),
        10: ((1921, 3200, False),),
    },
}
# B200 (sm_100): fused knob sets shared by every H, T -> ((lo, hi, knobs), ...) over every item count.
_B200_FUSED_KNOBS = {
    1: (
        (1, 320, _MW_HM | _SD | _CS | dict(mw_v6=False)),
        (321, 1120, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
        (1121, 1280, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
        (1281, 7680, _MW_HM | _SD | _CS | dict(mw_evict_first="waves", mw_first_early=0, mw_v_maskless=False)),
        (7681, _UNBOUNDED, _MW_HM | _SD | _CS | dict(mw_evict_first="waves", mw_first_early=0)),
    ),
    2: (
        (1, 160, _MW_HM | _SD | _CS | dict(mw_v6=False)),
        (161, 640, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
        (641, _UNBOUNDED, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_evict_first="waves", mw_first_early=0)),
    ),
    3: (
        (1, 200, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
        (201, 520, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
        (521, 720, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
        (721, 960, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
        (961, 1200, _MW_HC | dict(kq_full_valid=True, mw_prefix_l2_prefetch=False)),
        (1201, _UNBOUNDED, _MW_HM | _CS | dict(kq_full_valid=True, mw_prefix_l2_prefetch=False)),
    ),
    4: (
        (1, 560, _MW_HM | dict(mw_k_after_inverse=True, mw_weight_lane_tile=True)),
        (561, 640, _MW_G | _SD | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
        (641, 1120, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        (1121, 4080, _MW_G | _SD | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
        (4081, 8960, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        (8961, _UNBOUNDED, _MW_HM | _SD | _CS | dict(mw_unified_staging=False, mw_v6=False)),
    ),
    5: (
        (1, 160, _MW_HM | dict(mw_first_early=0)),
        (161, 240, _MW_HM | dict(mw_k_after_inverse=True, mw_weight_lane_tile=True)),
        (241, 560, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        (561, 580, _MW_HSC),
        (581, 680, _MW_G | _SD | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
        (681, 720, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
        (721, 960, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        (961, 1180, _MW_HC | dict(mw_prefix_l2_prefetch=False)),
        (1181, 1260, _MW_HSC | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        (1261, 1880, _MW_HSC | _K | _PP0 | dict(mw_prefix_l2_prefetch=False, mw_unified_staging=False, mw_v6=False)),
        (1881, 3600, _MW_HSC | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        (3601, 6080, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        (6081, 8000, _MW_G | _SD | _CS | _K | _PP0 | dict(mw_k_after_inverse=False, mw_unified_staging=False,
            mw_v6=False)),
        (8001, 8960, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        (8961, _UNBOUNDED, _MW_G | _SD | _CS | _K | _PP0 | dict(mw_k_after_inverse=False, mw_unified_staging=False,
            mw_v6=False)),
    ),
    6: (
        (1, 160, _MW_HSC | _PP0),
        (161, 220, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
        (221, 360, _MW_HSC | _PP0),
        (361, 400, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
        (401, 560, _MW_HSC | _PP0),
        (561, 640, _MW_G | _SD | _PP0 | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
        (641, 5120, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
        (5121, 8960, _MW_HSC | _PP0 | dict(mw_unified_staging=False)),
        (8961, _UNBOUNDED, _MW_HSC | _PP0 | dict(mw_k_after_inverse=False, mw_unified_staging=False)),
    ),
    7: (
        (1, 40, _MW_HSC | _K),
        (41, 160, _MW_HC),
        (161, 280, _MW_HSC | _K | _PP0),
        (281, 400, _MW_HC | _K | dict(mw_unified_staging=False, mw_v_maskless=False)),
        (401, 560, _MW_HSC | _K),
        (561, 1040, _MW_HC | _K | dict(mw_unified_staging=False, mw_v_maskless=False)),
        (1041, 1120, _MW_GK1 | _SD | _CS | _K | _PP0 | dict(mw_prefix_l2_prefetch=False, mw_unified_staging=False,
            mw_v6=False)),
        (1121, 2400, _MW_GK1 | _SD | _CS | _PP0 | dict(mw_prefix_l2_prefetch=False)),
        (2401, 2560, _MW_HSC | _K | _PP0 | dict(mw_k_after_inverse=False, mw_unified_staging=False, mw_v6=False)),
        (2561, 8960, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        (8961, _UNBOUNDED, _MW_HSC | _K | _PP0 | dict(mw_k_after_inverse=False, mw_unified_staging=False, mw_v6=False)),
    ),
    8: (
        (1, 280, _MW_HSC),
        (281, 480, _MW_HC | _K | _PP0),
        (481, 1160, _MW_HSC),
        (1161, 2240, _MW_G | _SD | _CS | dict(mw_v_maskless=False)),
        (2241, 2880, _MW_GK1 | _SD | _CS | dict(mw_evict_first="waves", mw_v_maskless=False)),
        (2881, 8960, _MW_HSC | dict(mw_v_maskless=False)),
        (8961, _UNBOUNDED, _MW_HSC | dict(mw_k_after_inverse=False, mw_v_maskless=False)),
    ),
}
# T -> H -> ((lo, hi, knobs), ...): an H's own knob sets, ahead of the shared ones at their items.
_B200_FUSED_KNOBS_BY_H = {
    1: {
        80: (
            (241, 320, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
            (1041, 1120, _MW_HM | _SD | _CS),
            (1281, 1680, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
            (1681, 2320, _MW_HM | _SD | _CS),
        ),
        40: (
            (961, 1120, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
            (3841, 7680, _MW_HM | _SD | _CS | dict(mw_evict_first="waves", mw_first_early=0)),
        ),
        20: (
            (321, 580, _MW_HM | _SD | _CS | dict(mw_v6=False)),
            (581, 1600, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_evict_first="waves", mw_first_early=0)),
            (5761, 7680, _MW_HM | _SD | _CS | dict(mw_evict_first="waves", mw_first_early=0)),
        ),
        10: (
            (281, 320, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
            (801, 960, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_evict_first="waves", mw_first_early=0)),
            (961, _UNBOUNDED, _MW_HM | _SD | _CS | dict(mw_evict_first="waves", mw_first_early=0, mw_v_maskless=False)),
        ),
    },
    2: {
        80: (
            (81, 160, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
            (10881, 30720, _MW_HSC | dict(kq_full_valid=True, mw_evict_first="waves", mw_first_early=0,
                mw_prefix_l2_prefetch=False)),
        ),
        40: (
            (121, 160, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
            (521, 600, _MW_HM | _SD | _CS),
            (601, 640, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_evict_first="waves", mw_first_early=0)),
            (3201, 4160, _MW_HSC | dict(kq_full_valid=True, mw_evict_first="waves", mw_first_early=0,
                mw_prefix_l2_prefetch=False)),
        ),
        20: (
            (161, 220, _MW_HM | _SD | _CS | dict(mw_v6=False)),
        ),
        10: (
            (1, 40, _MW_HM | dict(mw_k_after_inverse=True, mw_weight_lane_tile=True)),
            (161, 280, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
            (561, 640, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_evict_first="waves", mw_first_early=0)),
        ),
    },
    3: {
        80: (
            (1, 80, _MW_GK1 | _SD | _CS | dict(mw_conv_engine="regs")),
            (201, 240, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
            (481, 800, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
            (1121, 1240, _MW_GK1 | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0, mw_math_tables=True)),
        ),
        40: (
            (521, 720, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
            (1201, 1240, _MW_HC | dict(kq_full_valid=True, mw_prefix_l2_prefetch=False)),
        ),
        20: (
            (121, 200, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
            (541, 580, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
            (581, 620, _MW_G | _SD | dict(mw_k_after_inverse=True, mw_unified_staging=False, mw_v6=True)),
            (621, 800, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_evict_first="always", mw_first_early=0)),
        ),
        10: (
            (101, 200, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
            (321, 520, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
        ),
    },
    4: {
        80: (
            (1, 160, _MW_HM | dict(mw_first_early=0)),
            (241, 560, _MW_HM | _SD | _CS),
            (14081, 30720, _MW_HSC | dict(mw_unified_staging=False, mw_v6=False)),
            (30721, _UNBOUNDED, _MW_HM | _SD | _CS | dict(mw_kq_pingpong=True)),
        ),
        40: (
            (361, 480, _MW_HM | _SD | _CS),
            (481, 560, _MW_HM | _SD | _CS | dict(mw_history_math_warps=True)),
            (561, 680, _MW_G | _SD | _CS | dict(mw_kq_pingpong=True, mw_unified_staging=False, mw_v6=False)),
            (681, 760, _MW_HSC | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
            (1121, 1160, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
            (12801, 14080, _MW_HSC | dict(mw_unified_staging=False, mw_v6=False)),
            (14081, 17920, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
            (17921, _UNBOUNDED, _MW_HM | _SD | _CS | dict(mw_kq_pingpong=True)),
        ),
        20: (
            (521, 580, _MW_HSC | dict(mw_history_math_warps=True)),
            (961, 1140, _MW_HSC),
        ),
        10: (
            (641, 720, _MW_G | _SD | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
            (1061, 1120, _MW_G | _SD | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
        ),
    },
    5: {
        80: (
            (81, 160, _MW_HSC | _PP0),
            (241, 320, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (321, 480, _MW_HSC),
            (481, 560, _MW_HC),
            (581, 720, _MW_HSC),
            (721, 1200, _MW_HC | dict(mw_prefix_l2_prefetch=False)),
            (25601, _UNBOUNDED, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        ),
        40: (
            (241, 280, _MW_HM | dict(mw_k_after_inverse=True, mw_weight_lane_tile=True)),
            (561, 580, _MW_G | _SD | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
            (761, 960, _MW_HC | dict(mw_prefix_l2_prefetch=False)),
            (1161, 1180, _MW_HSC | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
            (14081, 17920, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        ),
        20: (
            (101, 120, _MW_H),
            (121, 160, _MW_HM | dict(mw_k_after_inverse=True, mw_weight_lane_tile=True)),
            (201, 240, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
            (501, 560, _MW_HSC),
            (641, 1120, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        ),
        10: (
            (81, 100, _MW_HM | dict(mw_k_after_inverse=True, mw_weight_lane_tile=True)),
            (151, 240, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
            (321, 480, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (561, 640, _MW_G | _SD | _PP0 | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
            (641, 680, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
        ),
    },
    6: {
        80: (
            (221, 360, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (561, 5120, _MW_HSC | _PP0 | dict(mw_unified_staging=False)),
            (5121, 8960, _MW_HSC | _PP0 | dict(mw_k_after_inverse=False, mw_unified_staging=False)),
            (25601, 28160, _MW_G | _SD | _CS | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        ),
        40: (
            (161, 220, _MW_HSC | _PP0),
            (361, 400, _MW_HSC),
            (641, 720, _MW_G | _SD | _PP0 | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
            (721, 840, _MW_HSC | _PP0 | dict(mw_unified_staging=False)),
            (4481, 5120, _MW_HSC | _PP0 | dict(mw_unified_staging=False)),
        ),
        20: (
            (1, 140, _MW_HM | _SD | _CS),
            (141, 160, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (361, 580, _MW_HSC | _PP0),
        ),
        10: (
            (1, 20, _MW_HM | _SD | _CS),
            (21, 140, _MW_HM | dict(mw_first_early=0)),
            (141, 150, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (151, 320, _MW_HSC),
            (321, 480, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (5121, _UNBOUNDED, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves",
                mw_prefix_l2_prefetch=False)),
        ),
    },
    7: {
        80: (
            (1, 40, _MW_HC),
            (241, 560, _MW_HC | _K | dict(mw_unified_staging=False, mw_v_maskless=False)),
            (2001, 2400, _MW_HSC | _K | _PP0 | dict(mw_prefix_l2_prefetch=False)),
            (2561, 8960, _MW_HSC | _K | _PP0 | dict(mw_k_after_inverse=False, mw_unified_staging=False, mw_v6=False)),
        ),
        40: (
            (1, 40, _MW_HC),
            (161, 280, _MW_HC | _K | dict(mw_unified_staging=False, mw_v_maskless=False)),
            (561, 640, _MW_G | _SD | _CS | _K | dict(mw_v_maskless=False)),
            (801, 840, _SD | _CS | _K | dict(mw_first_early=2)),
            (841, 880, _MW_HC | _K | _PP0 | dict(mw_prefix_l2_prefetch=False)),
            (1001, 1160, _MW_GK1 | _SD | _CS | _K | _PP0 | dict(mw_prefix_l2_prefetch=False, mw_unified_staging=False,
                mw_v6=False)),
            (1921, 2400, _MW_HSC | _K | _PP0 | dict(mw_k_after_inverse=False, mw_unified_staging=False, mw_v6=False)),
            (5121, 8960, _MW_HSC | _K | _PP0 | dict(mw_k_after_inverse=False, mw_unified_staging=False, mw_v6=False)),
        ),
        20: (
            (41, 160, _MW_HSC | _K | _PP0),
            (341, 400, _MW_HSC | _K | _PP0),
            (561, 580, _MW_HC | _K | dict(mw_v_maskless=False)),
            (1041, 1120, _MW_HC | _K | dict(mw_unified_staging=False, mw_v_maskless=False)),
            (1441, 1760, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
            (2241, 2560, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        ),
        10: (
            (41, 80, _MW_HSC | _K),
            (81, 290, _MW_HSC | _K | _PP0),
            (321, 400, _MW_HSC | _K | _PP0),
            (401, 560, _MW_HC | _K | dict(mw_v_maskless=False)),
            (721, 800, _MW_HSC),
            (801, 1120, _MW_GK1 | _SD | _CS | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
            (2401, 2560, _MW_GK1 | _SD | _CS | _PP0 | dict(mw_prefix_l2_prefetch=False)),
            (8961, _UNBOUNDED, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        ),
    },
    8: {
        80: (
            (241, 280, _MW_HC | _K | _PP0),
            (1041, 1120, _MW_H | _SD | _K | dict(mw_k_after_inverse=True)),
            (1121, 2560, _MW_G | _SD | _CS | dict(mw_v_maskless=False)),
            (2561, 2880, _MW_HSC | dict(mw_v_maskless=False)),
            (35841, _UNBOUNDED, _MW_HSC | dict(mw_k_after_inverse=False)),
        ),
        40: (
            (481, 560, _MW_HC | _K | _PP0),
            (561, 640, _MW_G | _SD | _CS),
            (961, 1080, _MW_H | _SD | _K),
            (2241, 9280, _MW_HSC | dict(mw_v_maskless=False)),
        ),
        20: (
            (261, 280, _MW_HC | _K | _PP0),
            (581, 640, _MW_G | _SD | _CS),
            (1121, 2240, _MW_GK1 | _SD | _CS | dict(mw_evict_first="waves", mw_v_maskless=False)),
            (4481, 5760, _MW_HSC | dict(mw_k_after_inverse=False, mw_v_maskless=False)),
        ),
        10: (
            (401, 480, _MW_HSC),
            (1121, 1200, _MW_G | _SD | _CS),
            (1201, _UNBOUNDED, _MW_GK1 | _SD | _CS | dict(mw_evict_first="waves", mw_v_maskless=False)),
        ),
    },
}

# ======================================================================================================== B300
# B300 (sm_103): separate rows shared by every H (B * H <= max_items).
_B300_SEP_T124 = (
    Row(80, _CONV_SD, _GDP_CIE),
    Row(560, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(640, _CONV_NTSD, _GDP_CIE),
    Row(1200, _CONV_NT, _GDP_CIE),
    Row(2000, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(4640, dict(l2so=True, shape_const=True), _GDP_CIE),
    Row(_UNBOUNDED, _CONV_SMALL_TUNED, _GDP_CIE),
)
_B300_SEP_T3 = (
    Row(80, _CONV_SD, _GDP_CIE),
    Row(560, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(640, dict(l2so=True, shape_const=True), _GDP_CIE),
    Row(960, _CONV_NT, _GDP_CIE),
    Row(1120, dict(l2so=True, shape_const=True), _GDP_CIE),
    Row(1200, _CONV_NT, _GDP_CIE),
    Row(1280, dict(l2so=True, shape_const=True), _GDP_CIE),
    Row(1920, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(4320, _CONV_SMALL_LA, _GDP_CIE),
    Row(12800, _CONV_SMALL_TUNED, _GDP_CIE),
    Row(17920, dict(_CONV_SMALL_TUNED, diet=_DIET_NO_UMOD, l2state="normal", lookahead=592), _GDP_CI_SD),
    Row(_UNBOUNDED, dict(_CONV_SMALL_TUNED, l2state="normal", lookahead=592), _GDP_CIE),
)
_B300_SEP_T567 = (
    Row(640, _CONV_SMALL_TUNED, _GDP_CI),
    Row(720, _CONV_SMALL_LA, _GDP_CI),
    Row(1280, _CONV_SMALL_V4, _GDP_CI),
    Row(5040, _SMEM_SN, _GDP_CI),
    Row(15200, dict(l2so=True), _GDP_CI),
    Row(_UNBOUNDED, _CONV_SMALL_TUNED, _GDP_CI),
)
_B300_SEP_T8 = (
    Row(640, _CONV_SMALL_TUNED, _GDP_NONE),
    Row(720, _CONV_SMALL_LA, _GDP_NONE),
    Row(1280, _CONV_SMALL_V4, _GDP_CIE),
    Row(5040, _SMEM_SN, _GDP_CIE),
    Row(15200, dict(l2so=True), _GDP_CIE),
    Row(_UNBOUNDED, _CONV_SMALL_TUNED, _GDP_CIE),
)
_B300_SEPARATE = {1: _B300_SEP_T124, 2: _B300_SEP_T124, 3: _B300_SEP_T3, 4: _B300_SEP_T124, 5: _B300_SEP_T567,
    6: _B300_SEP_T567, 7: _B300_SEP_T567, 8: _B300_SEP_T8}
# T -> H -> ((first item, Row), ...): an H's own rows, ahead of the shared ones at their items (an override
# covers part of the item axis, so it carries its first item).
_B300_SEPARATE_BY_H = {
    3: {
        80: (
            (1761, Row(1920, _CONV_SMALL_LA, _GDP_CIE)),
            (3841, Row(4320, _CONV_SMALL_TUNED, _GDP_CIE)),
        ),
        20: (
            (1121, Row(1200, dict(l2so=True, shape_const=True), _GDP_CIE)),
            (1761, Row(3200, dict(_CONV_SMALL_LA, group=1), _GDP_CIE)),
        ),
        10: (
            (1121, Row(1280, dict(_CONV_SMALL_LA, group=1), _GDP_CIE)),
            (1761, Row(2560, dict(l2so=True, shape_const=True), _GDP_CIE)),
            (3361, Row(3520, dict(l2so=True, lookahead=296, shape_const=True, taps_early=True), _GDP_CIE)),
            (3521, Row(4320, dict(l2so=True, lookahead=296, shape_const=True), _GDP_CIE)),
        ),
    },
}
# B300 (sm_103): fused item ranges shared by every H, T -> ((lo, hi), ...).
_B300_FUSED_ITEMS = {
    1: ((1, _UNBOUNDED),),
    2: ((1, _UNBOUNDED),),
    3: ((1, 1200), (1281, 1760), (4321, _UNBOUNDED)),
    4: ((1, _UNBOUNDED),),
    5: ((1, _UNBOUNDED),),
    6: ((1, _UNBOUNDED),),
    7: ((1, _UNBOUNDED),),
    8: ((1, _UNBOUNDED),),
}
# T -> H -> ((lo, hi, fused), ...): an H's own fused / separate decision at those items.
_B300_FUSED_ITEMS_BY_H = {
    3: {
        80: ((4321, 7040, False),),
        40: ((1761, 1920, True), (3521, 4320, True)),
        20: ((581, 640, False), (961, 1200, False), (3201, 4320, True)),
        10: ((561, 640, False), (1041, 1200, False), (2561, 3360, True)),
    },
}
# B300 (sm_103): fused knob sets shared by every H, T -> ((lo, hi, knobs), ...) over every item count.
_B300_FUSED_KNOBS = {
    1: (
        (1, 560, _MW_HM | _SD | _CS | dict(mw_first_early=0, mw_v6=False)),
        (561, 960, _MW_HM | _SD | _CS),
        (961, 1920, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_evict_first="waves", mw_first_early=0)),
        (1921, _UNBOUNDED, _MW_HM | _SD | _CS | dict(mw_evict_first="waves")),
    ),
    2: (
        (1, 120, _MW_HM | _SD | _CS | dict(mw_first_early=0, mw_v6=False)),
        (121, 200, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
        (201, 240, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
        (241, 480, _MW_HM | _SD | _CS),
        (481, _UNBOUNDED, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_evict_first="waves", mw_first_early=0)),
    ),
    3: (
        (1, 1240, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
        (1241, 2240, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_v_maskless=False)),
        (2241, 5280, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_evict_first="waves")),
        (5281, _UNBOUNDED, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
    ),
    4: (
        (1, 280, _MW_HM),
        (281, 360, _MW_HSC | dict(mw_v6=False)),
        (361, 580, _MW_HM | _SD | _CS),
        (581, 640, _MW_G | _SD | _CS | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
        (641, 1080, _MW_H | _SD | dict(mw_unified_staging=False)),
        (1081, 1120, _MW_HSC | dict(mw_prefix_l2_prefetch=False)),
        (1121, 5120, _MW_G | _SD | _CS | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
        (5121, 8960, _MW_HM | _SD | _CS | dict(mw_evict_first="waves")),
        (8961, _UNBOUNDED, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_math_tables=True,
            mw_unified_staging=False, mw_v6=False)),
    ),
    5: (
        (1, 60, _MW_GK1 | _SD | _CS | dict(mw_v6=False)),
        (61, 280, _MW_H),
        (281, 600, _MW_HSC),
        (601, 640, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
        (641, 760, _MW_HSC),
        (761, 1200, _MW_HM | _SD | _CS | dict(mw_prefix_l2_prefetch=False)),
        (1201, _UNBOUNDED, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False,
            mw_v6=False)),
    ),
    6: (
        (1, 10, _MW_H | _SD | _PP0),
        (11, 80, _MW_H | _PP0),
        (81, 400, _MW_HC),
        (401, 560, _MW_HSC | _PP0),
        (561, 840, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
        (841, 960, _MW_HM | _SD | _CS | _K | dict(mw_prefix_l2_prefetch=False)),
        (961, 1040, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
        (1041, 1200, _MW_HM | _SD | _CS | _K | dict(mw_prefix_l2_prefetch=False)),
        (1201, 3200, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
        (3201, 4320, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
        (4321, _UNBOUNDED, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
    ),
    7: (
        (1, 40, _MW_H | _K),
        (41, 560, _MW_HC | _K),
        (561, 960, _MW_HM | _SD | _CS | _K | _PP0),
        (961, 1280, _MW_HM | _SD | _CS | _K | dict(mw_prefix_l2_prefetch=False)),
        (1281, 2560, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
        (2561, 5760, _MW_HM | _SD | _CS | _K | _PP0),
        (5761, _UNBOUNDED, _MW_HSC | _K | dict(mw_unified_staging=False)),
    ),
    8: (
        (1, 80, _MW_HC | _PP0),
        (81, 480, _MW_HSC | _K),
        (481, 1160, _MW_HSC),
        (1161, 4320, _MW_G | _SD | _CS | dict(mw_evict_first="waves")),
        (4321, 7680, _MW_HSC | dict(mw_u_pad_literal=False)),
        (7681, _UNBOUNDED, _MW_HSC | dict(mw_first_early=0)),
    ),
}
# T -> H -> ((lo, hi, knobs), ...): an H's own knob sets, ahead of the shared ones at their items.
_B300_FUSED_KNOBS_BY_H = {
    1: {
        80: (
            (961, 2080, _MW_HM | _SD | _CS),
            (2561, 20480, _MW_HM | _SD | _CS | dict(mw_evict_first="waves", mw_first_early=0)),
        ),
        40: (
            (961, 12800, _MW_HM | _SD | _CS | dict(mw_evict_first="waves", mw_first_early=0)),
        ),
        20: (
            (181, 240, _MW_HM | _SD | _CS),
            (241, 280, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
            (301, 640, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
            (641, 960, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_evict_first="waves", mw_first_early=0)),
        ),
        10: (
            (151, 280, _MW_HM | _SD | _CS),
            (281, 560, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
            (561, 960, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_evict_first="waves", mw_first_early=0)),
        ),
    },
    2: {
        80: (
            (81, 240, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
            (401, 560, _MW_HC),
            (10881, _UNBOUNDED, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_k_after_inverse=False)),
        ),
        40: (
            (481, 560, _MW_HM | _SD | _CS | dict(mw_first_early=0, mw_v6=False)),
            (561, 600, _MW_HM | _SD | _CS),
        ),
        20: (
            (121, 140, _MW_HM | _SD | _CS | dict(mw_first_early=0, mw_v6=False)),
            (141, 240, _MW_HM | _SD | _CS),
            (401, 460, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
            (461, 480, _MW_HM | _SD | _CS | dict(kq_full_valid=False, mw_evict_first="waves", mw_first_early=0)),
        ),
        10: (
            (151, 200, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
            (241, 400, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
            (401, 480, _MW_HM | _SD | _CS | dict(mw_first_early=0, mw_v6=False)),
        ),
    },
    3: {
        80: (
            (1041, 1120, _MW_H | _SD | dict(kq_full_valid=True)),
            (1441, 1760, _MW_G | _SD | _CS | dict(kq_full_valid=True)),
        ),
        40: (
            (3521, 5280, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
        ),
        20: (
            (561, 580, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
            (1241, 1600, _MW_G | _SD | _CS | dict(kq_full_valid=True)),
            (1601, 1760, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
            (5281, 7680, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_evict_first="waves")),
        ),
        10: (
            (321, 570, _MW_HM | _SD | _CS | dict(kq_full_valid=True, mw_first_early=0)),
            (3921, 5280, _MW_HM | _SD | _CS | dict(kq_full_valid=True)),
        ),
    },
    4: {
        80: (
            (1, 160, _MW_HM | dict(mw_first_early=0)),
            (241, 360, _MW_HM | _SD | _CS),
            (401, 960, _MW_HSC),
            (1081, 1120, _MW_H | _SD | dict(mw_unified_staging=False)),
            (1121, 1280, _MW_G | _SD | dict(mw_unified_staging=False)),
            (8961, _UNBOUNDED, _MW_HM | _SD | _CS | dict(mw_kq_pingpong=True)),
        ),
        40: (
            (281, 360, _MW_HM),
            (561, 600, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
            (601, 640, _MW_H | _SD | dict(mw_unified_staging=False)),
            (681, 960, _MW_H | _SD | dict(mw_prefix_l2_prefetch=True, mw_unified_staging=False)),
            (1081, 1160, _MW_HM | _SD | _CS | dict(mw_prefix_l2_prefetch=False)),
            (8961, _UNBOUNDED, _MW_HM | _SD | _CS | dict(mw_kq_pingpong=True)),
        ),
        20: (
            (361, 580, _MW_HSC | dict(mw_v6=False)),
            (641, 1080, _MW_HSC | dict(mw_prefix_l2_prefetch=False)),
            (4641, 8960, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_math_tables=True,
                mw_unified_staging=False, mw_v6=False)),
        ),
        10: (
            (1, 30, _MW_HM | dict(mw_weight_lane_tile=True)),
            (321, 560, _MW_GK1 | _SD | _CS | dict(mw_first_early=0, mw_unified_staging=False)),
            (561, 580, _MW_G | _SD | _CS | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
            (801, 960, _MW_H | _SD | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
            (961, 1080, _MW_HSC | dict(mw_prefix_l2_prefetch=False)),
            (3841, 8960, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_math_tables=True,
                mw_unified_staging=False, mw_v6=False)),
        ),
    },
    5: {
        80: (
            (1, 60, _MW_H),
            (161, 240, _MW_HM),
            (241, 800, _MW_HSC),
            (801, 960, _MW_H | _SD | dict(mw_unified_staging=False)),
            (961, 1200, _MW_HSC | dict(mw_prefix_l2_prefetch=False)),
            (1521, 1760, _MW_H | _SD | dict(mw_k_after_inverse=True, mw_unified_staging=False)),
        ),
        40: (
            (41, 60, _MW_H),
            (561, 600, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
            (1201, 2560, _MW_G | _SD | _CS | _PP0 | dict(mw_unified_staging=False, mw_v6=False)),
        ),
        20: (
            (241, 300, _MW_HC),
            (601, 760, _MW_HM | _SD | _CS | dict(mw_prefix_l2_prefetch=False)),
            (1121, 1200, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False,
                mw_v6=False)),
        ),
        10: (
            (61, 140, _MW_HM),
            (141, 290, _MW_HSC | dict(mw_v6=False)),
            (291, 320, _MW_HC),
            (321, 560, _MW_GK1 | _SD | _CS),
            (561, 720, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
            (721, 760, _MW_HM | _SD | _CS | dict(mw_prefix_l2_prefetch=False)),
        ),
    },
    6: {
        80: (
            (1, 10, _MW_H | _PP0),
            (161, 960, _MW_HM | _SD | _CS | _K | _PP0),
            (961, 1120, _MW_HSC | dict(mw_prefix_l2_prefetch=False)),
            (1121, 1920, _MW_HSC | _PP0),
            (1921, 7680, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False,
                mw_v6=False)),
        ),
        40: (
            (1, 10, _MW_H | _PP0),
            (321, 400, _MW_HSC),
            (641, 840, _MW_HC | _PP0 | dict(mw_unified_staging=False)),
            (961, 1280, _MW_HM | _SD | _CS | _K | dict(mw_prefix_l2_prefetch=False)),
            (1281, 2560, _MW_HM | _SD | _CS | _K | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (2561, 3840, _MW_HSC | _PP0 | dict(mw_evict_first="waves")),
            (3841, 4320, _MW_HM | _SD | _CS | dict(mw_first_early=0)),
        ),
        20: (
            (11, 100, _MW_H | _SD | _PP0),
            (101, 160, _MW_HSC),
            (161, 580, _MW_HSC | _PP0),
            (581, 640, _MW_G | _SD | _CS | _PP0),
            (641, 840, _MW_HM | _SD | _CS | _K | dict(mw_prefix_l2_prefetch=False)),
            (1041, 1200, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
        ),
        10: (
            (11, 30, _MW_GK1 | _SD | _CS | dict(mw_v6=False)),
            (31, 80, _MW_H | _SD | _PP0),
            (241, 320, _MW_HSC),
            (321, 400, _MW_HM | _SD | _CS | _K | dict(mw_prefix_l2_prefetch=False)),
            (641, 960, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (3201, 4000, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (4001, _UNBOUNDED, _MW_HM | _SD | _CS),
        ),
    },
    7: {
        80: (
            (1, 160, _MW_HSC),
            (161, 240, _MW_HM | _SD | _CS | _K | _PP0),
            (241, 560, _MW_HSC | _K),
            (961, 2000, _MW_HM | _SD | _CS | _K | _PP0),
            (2001, 2160, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves")),
            (2161, 2320, _MW_HSC | _K | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (2321, 2560, _MW_HSC | _K | dict(mw_evict_first="waves", mw_unified_staging=False)),
            (2561, 5760, _MW_HSC | _K | dict(mw_unified_staging=False)),
            (25601, 35840, _MW_HC | _K | dict(mw_first_early=0, mw_unified_staging=False)),
            (35841, _UNBOUNDED, _MW_HSC | _K | dict(mw_first_early=0, mw_unified_staging=False, mw_v6=False)),
        ),
        40: (
            (41, 80, _MW_H | _K),
            (81, 160, _MW_HSC),
            (161, 240, _MW_HSC | _K | _PP0),
            (401, 560, _MW_HSC | _K),
            (561, 600, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
            (601, 680, _MW_HSC | _K),
            (1081, 1920, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_prefix_l2_prefetch=False)),
            (1921, 3520, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves")),
            (3521, 5760, _MW_HSC | _K | dict(mw_unified_staging=False)),
        ),
        20: (
            (561, 580, _MW_HC | _K),
            (581, 640, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False)),
            (5761, 8640, _MW_HC | _K | dict(mw_first_early=0, mw_unified_staging=False)),
        ),
        10: (
            (21, 40, _MW_HC | _K),
            (221, 240, _MW_HSC | _K),
            (641, 1280, _MW_HM | _SD | _CS | _K | _PP0 | dict(mw_evict_first="waves", mw_prefix_l2_prefetch=False)),
            (5761, _UNBOUNDED, _MW_HM | _SD | _CS | _K | _PP0),
        ),
    },
    8: {
        80: (
            (81, 160, _MW_HC | _PP0),
            (561, 720, _MW_HSC | _K | _PP0),
            (721, 880, _MW_HC | _K | _PP0 | dict(mw_prefix_l2_prefetch=False)),
            (1121, 1160, _MW_G | _SD | _CS | dict(mw_evict_first="waves")),
            (3841, 4320, _MW_HSC | dict(mw_u_pad_literal=False)),
        ),
        40: (
            (81, 240, _MW_HSC | _K | _PP0),
            (401, 560, _MW_HSC | _K | _PP0),
            (561, 600, _MW_G | _SD | _CS | _PP0 | dict(mw_evict_first="waves", mw_unified_staging=False, mw_v6=False)),
            (601, 720, _MW_HSC | _K),
            (4161, 7680, _MW_HSC | dict(mw_first_early=0)),
        ),
        20: (
            (41, 80, _MW_HSC | _K),
            (481, 640, _MW_HSC | _K | _PP0 | dict(mw_unified_staging=False)),
            (1121, 1160, _MW_G | _SD | _CS | dict(mw_evict_first="waves")),
            (7681, _UNBOUNDED, _MW_HSC | dict(mw_u_pad_literal=False)),
        ),
        10: (
            (1, 80, _MW_HSC | _K),
            (401, 480, _MW_HSC),
            (561, 640, _MW_G | _SD | _CS | dict(mw_evict_first="waves")),
            (1161, 1280, _MW_HSC),
            (4321, _UNBOUNDED, _MW_G | _SD | _CS | dict(mw_evict_first="waves")),
        ),
    },
}

# ================================================================================================ per architecture
# Tuned with the op owning the whole GPU (148 SMs; in_proj before it, chained by PDL). When the op runs concurrently
# with other kernels (e.g. a shortcut-MoE expert branch on another stream), the best family / knobs can differ; retune
# for that case.
PORTFOLIOS = {"sm_100": _B200_SEPARATE, "sm_103": _B300_SEPARATE}
PORTFOLIOS_BY_H = {"sm_100": _B200_SEPARATE_BY_H, "sm_103": _B300_SEPARATE_BY_H}
FUSED_MULTI_WAVE_ITEMS_BY_ARCH = {"sm_100": _B200_FUSED_ITEMS, "sm_103": _B300_FUSED_ITEMS}
FUSED_MULTI_WAVE_ITEMS_BY_H = {"sm_100": _B200_FUSED_ITEMS_BY_H, "sm_103": _B300_FUSED_ITEMS_BY_H}
FUSED_MULTI_WAVE_KNOBS_BY_ARCH = {"sm_100": _B200_FUSED_KNOBS, "sm_103": _B300_FUSED_KNOBS}
FUSED_MULTI_WAVE_KNOBS_BY_H = {"sm_100": _B200_FUSED_KNOBS_BY_H, "sm_103": _B300_FUSED_KNOBS_BY_H}

# A ring layout listed here replaces an architecture's fused entries of a T (shared and per-H): on B200 at T8 the
# canonical layout's wrap costs move the fused / separate edges.
FUSED_MULTI_WAVE_ITEMS_LAYOUT = {
    "canonical": {"sm_100": {8: ((1, 2240), (25601, _UNBOUNDED))}},
}
FUSED_MULTI_WAVE_KNOBS_LAYOUT = {
    "canonical": {"sm_100": {8: ((1, 240, _MW_HSC), (241, 400, _MW_HC), (401, 580, _MW_HSC), (581, 680, _SD | _CS),
                                 (681, 920, _MW_G | _SD | _CS), (921, 1160, _MW_HC), (1161, 16400, _MW_G | _SD | _CS),
                                 (16401, _UNBOUNDED, _MW_HSC))}},
}


# ---------------------------------------------------------------------------------------------- gated norm placement
# Norm-on tables (gated_norm only; norm-off calls never read them). A norm-on call starts from the norm-off decision
# at its exact (arch, T, H, items); the rows only add to it. Per arch, T and H (GATED_NORM_HEADS, nearest on a log
# scale), rows (lo, hi, placement if fused, placement if separate, family override, fused knob delta, separate delta)
# over items = B * H, first match wins:
#   placement       "standalone" (gated_norm.GatedNormKernel, PDL dependent) or an epilogue (gated_norm.EPILOGUE_IMPLS)
#   override        None (the norm-off family) or True / False
#   knob delta      None or {knob: value} over the norm-off fused knobs
#   separate delta  None or {"conv": {...}, "gdp": {...}} over the norm-off separate row
# Every placement writes the same bytes, so the tables trade speed only. Rows are measured per arch (NVFP4 in_proj,
# PDL); bounds lie at geometric midpoints between measured item counts.
# Like the norm-off tables, tuned with the op owning the whole GPU (see the per-architecture note).
# sm_100 (B200).
GATED_NORM_TABLE_SM100 = {
    1: {
        6: (
            (1, 144, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (145, 720, 'shared_row', 'shared_row', None, None, None),
            (721, _UNBOUNDED, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
        ),
        10: (
            (1, 120, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (121, 1200, 'shared_row', 'shared_row', None, None, None),
            (1201, 3520, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
            (3521, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        20: (
            (1, 160, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (161, 1120, 'shared_row', 'shared_row', None, None, None),
            (1121, 1600, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
            (1601, 4960, 'shared_row', 'shared_row', False, None, None),
            (4961, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        24: (
            (1, 144, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (145, 1344, 'shared_row', 'shared_row', None, None, None),
            (1345, 1536, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
            (1537, 4992, 'shared_row', 'shared_row', False, None, None),
            (4993, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        40: (
            (1, 160, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (161, 1240, 'shared_row', 'shared_row', None, None, None),
            (1241, 1600, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
            (1601, 5120, 'shared_row', 'shared_row', False, None, None),
            (5121, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        80: (
            (1, 240, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (241, 880, 'shared_row', 'shared_row', None, None, None),
            (881, 2560, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
            (2561, 3200, 'shared_row', 'shared_row', False, None, {'conv': {'stage': 'regs'}}),
            (3201, 5120, 'shared_row', 'shared_row', False, None, None),
            (5121, 10240, 'shared_row', 'shared_row', None, None, {'conv': {'lookahead': 0, 'min_blocks': 4}}),
            (10241, 15360, 'standalone', 'shared_row', None, None, None),
            (15361, _UNBOUNDED, 'standalone', 'standalone', None, None, {'conv': {'min_blocks': 4}}),
        ),
    },
    2: {
        6: (
            (1, 144, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (145, 1248, 'shared_row', 'shared_row', None, None, None),
            (1249, 1344, 'shared_row', 'shared_row', None, {'mw_prefix_l2_prefetch': False}, None),
            (1345, 1536, 'shared_row', 'shared_row', False, None, {'conv': {'stage': 'regs'}}),
            (1537, 2208, 'shared_row', 'shared_row', False, None, None),
            (2209, _UNBOUNDED, 'shared_row', 'shared_row', False, None, {'conv': {'diet': ['hoist', 'unsigned_mod', 'wrap_addr']}}),
        ),
        10: (
            (1, 60, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (61, 2880, 'shared_row', 'shared_row', None, None, None),
            (2881, 3680, 'shared_row', 'shared_row', False, None, None),
            (3681, 3840, 'shared_row', 'shared_row', False, None, {'conv': {'diet': ['hoist', 'unsigned_mod', 'wrap_addr']}}),
            (3841, 4000, 'standalone', 'shared_row', None, None, None),
            (4001, 4160, 'standalone', 'shared_row', False, None, {'conv': {'diet': ['hoist', 'unsigned_mod', 'wrap_addr']}}),
            (4161, 4320, 'standalone', 'shared_row', False, None, None),
            (4321, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        20: (
            (1, 80, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (81, 2880, 'shared_row', 'shared_row', None, None, None),
            (2881, 4640, 'shared_row', 'shared_row', False, None, {'conv': {'diet': ['hoist', 'unsigned_mod', 'wrap_addr']}}),
            (4641, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        24: (
            (1, 144, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (145, 744, 'shared_row', 'shared_row', None, None, None),
            (745, 768, 'shared_row', 'shared_row', None, {'mw_evict_first': 'always'}, None),
            (769, 960, 'shared_row', 'shared_row', None, None, None),
            (961, 1152, 'shared_row', 'shared_row', None, {'mw_prefix_l2_prefetch': False}, None),
            (1153, _UNBOUNDED, 'shared_row', 'shared_row', False, None, None),
        ),
        40: (
            (1, 1240, 'shared_row', 'shared_row', None, None, None),
            (1241, 1280, 'shared_row', 'shared_row', None, {'mw_prefix_l2_prefetch': False}, None),
            (1281, 1600, 'shared_row', 'shared_row', None, None, None),
            (1601, 1920, 'shared_row', 'shared_row', None, {'mw_evict_first': None}, None),
            (1921, 4800, 'shared_row', 'shared_row', False, None, None),
            (4801, 5120, 'shared_row', 'shared_row', False, None, {'conv': {'taps_early': True}}),
            (5121, 6720, 'shared_row', 'shared_row', False, None, None),
            (6721, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        80: (
            (1, 1200, 'shared_row', 'shared_row', None, None, None),
            (1201, 1280, 'shared_row', 'shared_row', None, {'mw_evict_first': None}, None),
            (1281, 2560, 'shared_row', 'shared_row', None, None, None),
            (2561, 7680, 'shared_row', 'shared_row', False, None, None),
            (7681, 10240, 'standalone', 'shared_row', None, None, None),
            (10241, 10880, 'standalone', 'shared_row', True, None, None),
            (10881, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
    },
    3: {
        6: (
            (1, 138, 'epilogue', 'epilogue', None, None, None),
            (139, 144, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (145, 528, 'epilogue', 'epilogue', None, None, None),
            (529, 576, 'epilogue', 'epilogue', True, {'mw_evict_first': 'always'}, None),
            (577, 624, 'epilogue', 'epilogue', None, None, {'conv': {'l2so': False}}),
            (625, 960, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (961, 1008, 'shared_row', 'epilogue', None, None, None),
            (1009, 1248, 'shared_row', 'shared_row', None, None, None),
            (1249, 1296, 'shared_row', 'shared_row', False, None, None),
            (1297, 1344, 'shared_row', 'shared_row', False, None, {'conv': {'lookahead': 296, 'vec': 4, 'min_blocks': 8}}),
            (1345, _UNBOUNDED, 'shared_row', 'shared_row', None, None, None),
        ),
        10: (
            (1, 10, 'shared_row', 'epilogue', None, {'kq_full_valid': None}, None),
            (11, 560, 'epilogue', 'epilogue', None, None, None),
            (561, 640, 'epilogue', 'epilogue', None, None, {'conv': {'l2state': 'normal'}}),
            (641, 880, 'epilogue', 'epilogue', None, None, None),
            (881, 960, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_prefix_l2_prefetch': False}, None),
            (961, 1280, 'epilogue', 'shared_row', None, None, None),
            (1281, 1360, 'epilogue', 'shared_row', None, {'mw_evict_first': 'always'}, None),
            (1361, 1440, 'epilogue', 'shared_row', None, None, {'conv': {'lookahead': 296}}),
            (1441, _UNBOUNDED, 'epilogue', 'shared_row', None, None, None),
        ),
        20: (
            (1, 460, 'epilogue', 'epilogue', None, None, None),
            (461, 480, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (481, 540, 'epilogue', 'epilogue', None, None, None),
            (541, 560, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_first_early': 0, 'mw_math_tables': False}, None),
            (561, 580, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (581, 600, 'epilogue', 'shared_row', False, None, None),
            (601, 800, 'epilogue', 'shared_row', None, None, None),
            (801, 960, 'epilogue', 'shared_row', None, {'mw_evict_first': 'always'}, None),
            (961, 1440, 'shared_row', 'shared_row', None, None, None),
            (1441, 1600, 'epilogue', 'shared_row', None, {'mw_evict_first': 'always'}, None),
            (1601, 3520, 'epilogue', 'shared_row', None, None, None),
            (3521, _UNBOUNDED, 'epilogue', 'standalone', None, None, None),
        ),
        24: (
            (1, 24, 'shared_row', 'epilogue', None, {'mw_conv_engine': 'regs'}, None),
            (25, 120, 'epilogue', 'epilogue', None, None, None),
            (121, 144, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (145, 552, 'epilogue', 'epilogue', None, None, None),
            (553, 576, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (577, 768, 'epilogue', 'epilogue', None, None, None),
            (769, 960, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (961, 1152, 'shared_row', 'epilogue', True, None, None),
            (1153, 1344, 'shared_row', 'shared_row', None, None, None),
            (1345, 1536, 'epilogue', 'shared_row', None, {'mw_evict_first': 'always'}, None),
            (1537, 3456, 'epilogue', 'shared_row', None, None, None),
            (3457, _UNBOUNDED, 'epilogue', 'standalone', None, None, None),
        ),
        40: (
            (1, 40, 'shared_row', 'epilogue', None, {'mw_math_tables': False}, None),
            (41, 600, 'epilogue', 'epilogue', None, None, None),
            (601, 640, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (641, 960, 'epilogue', 'epilogue', None, None, None),
            (961, 1200, 'shared_row', 'epilogue', None, None, None),
            (1201, 3200, 'shared_row', 'shared_row', None, None, None),
            (3201, 9920, 'shared_row', 'standalone', None, None, None),
            (9921, _UNBOUNDED, 'shared_row', 'standalone', None, None, {'conv': {'lookahead': None}}),
        ),
        80: (
            (1, 80, 'epilogue', 'epilogue', None, {'mw_history_waves': 0}, None),
            (81, 240, 'shared_row', 'epilogue', None, None, None),
            (241, 880, 'epilogue', 'epilogue', None, None, None),
            (881, 960, 'epilogue', 'epilogue', None, {'mw_inverse_select_diet': False}, None),
            (961, 1200, 'epilogue', 'epilogue', None, None, None),
            (1201, 1280, 'epilogue', 'epilogue', None, None, {'conv': {'group': 4}}),
            (1281, 2560, 'epilogue', 'epilogue', None, None, None),
            (2561, 9600, 'epilogue', 'standalone', None, None, None),
            (9601, 10240, 'epilogue', 'standalone', None, None, {'conv': {'lookahead': 592}}),
            (10241, _UNBOUNDED, 'epilogue', 'standalone', None, None, None),
        ),
    },
    4: {
        6: (
            (1, 138, 'epilogue', 'epilogue', None, None, None),
            (139, 144, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (145, 384, 'epilogue', 'epilogue', None, None, None),
            (385, 528, 'shared_row', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (529, 912, 'shared_row', 'epilogue', None, None, None),
            (913, 960, 'shared_row', 'epilogue', None, {'mw_evict_first': 'always', 'mw_unified_staging': True, 'mw_prefix_l2_prefetch': False}, None),
            (961, 1200, 'shared_row', 'epilogue', None, None, None),
            (1201, 1488, 'shared_row', 'shared_row', None, None, None),
            (1489, _UNBOUNDED, 'shared_row', 'shared_row', None, None, {'conv': {'group': 1}}),
        ),
        10: (
            (1, 320, 'epilogue', 'epilogue', None, None, None),
            (321, 400, 'shared_row', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (401, 480, 'shared_row', 'epilogue', None, {'mw_first_early': 0}, None),
            (481, 880, 'shared_row', 'epilogue', None, None, None),
            (881, 960, 'shared_row', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (961, 1040, 'shared_row', 'shared_row', None, None, {'conv': {'min_blocks': 8}}),
            (1041, _UNBOUNDED, 'shared_row', 'shared_row', None, None, None),
        ),
        20: (
            (1, 440, 'epilogue', 'epilogue', None, None, None),
            (441, 460, 'shared_row', 'epilogue', None, None, None),
            (461, 480, 'shared_row', 'epilogue', None, {'mw_math_tables': False}, None),
            (481, 960, 'shared_row', 'epilogue', None, None, None),
            (961, 1120, 'shared_row', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (1121, 4160, 'shared_row', 'shared_row', None, None, None),
            (4161, 6080, 'shared_row', 'standalone', None, None, None),
            (6081, 6400, 'shared_row', 'standalone', None, None, {'conv': {'lookahead': None}}),
            (6401, _UNBOUNDED, 'shared_row', 'standalone', False, None, {'conv': {'diet': ['hoist', 'unsigned_mod', 'wrap_addr']}}),
        ),
        24: (
            (1, 480, 'epilogue', 'epilogue', None, None, None),
            (481, 504, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (505, 552, 'shared_row', 'epilogue', None, None, None),
            (553, 576, 'shared_row', 'epilogue', None, {'mw_kq_pingpong': True}, None),
            (577, 768, 'shared_row', 'epilogue', None, None, None),
            (769, 960, 'shared_row', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (961, 1344, 'shared_row', 'epilogue', None, None, None),
            (1345, 1728, 'shared_row', 'epilogue', True, None, None),
            (1729, 2880, 'shared_row', 'epilogue', None, None, None),
            (2881, 3456, 'shared_row', 'shared_row', None, None, {'conv': {'group': 1}}),
            (3457, 5952, 'shared_row', 'standalone', None, None, None),
            (5953, 6144, 'shared_row', 'standalone', None, None, {'conv': {'diet': ['hoist', 'unsigned_mod', 'wrap_addr']}}),
            (6145, _UNBOUNDED, 'shared_row', 'standalone', None, None, None),
        ),
        40: (
            (1, 120, 'epilogue', 'epilogue', None, None, None),
            (121, 200, 'shared_row', 'epilogue', None, None, None),
            (201, 480, 'epilogue', 'epilogue', None, None, None),
            (481, 600, 'shared_row', 'epilogue', None, None, None),
            (601, 640, 'shared_row', 'epilogue', None, {'kq_full_valid': False, 'mw_prefix_l2_prefetch': False}, None),
            (641, 920, 'shared_row', 'epilogue', None, None, None),
            (921, 1120, 'shared_row', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (1121, 1200, 'shared_row', 'epilogue', None, None, None),
            (1201, 3840, 'shared_row', 'shared_row', None, None, None),
            (3841, 12800, 'shared_row', 'standalone', None, None, None),
            (12801, _UNBOUNDED, 'standalone', 'standalone', None, None, None),
        ),
        80: (
            (1, 160, 'shared_row', 'epilogue', None, {'kq_full_valid': False}, None),
            (161, 400, 'shared_row', 'epilogue', None, {'mw_math_tables': False}, None),
            (401, 480, 'epilogue', 'epilogue', None, None, None),
            (481, 880, 'shared_row', 'epilogue', None, None, None),
            (881, 960, 'shared_row', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (961, 2560, 'shared_row', 'epilogue', None, None, None),
            (2561, 3840, 'shared_row', 'shared_row', None, None, None),
            (3841, 10240, 'shared_row', 'standalone', None, None, None),
            (10241, 15360, 'standalone', 'standalone', True, None, None),
            (15361, _UNBOUNDED, 'standalone', 'standalone', None, None, None),
        ),
    },
    5: {
        6: (
            (1, 90, 'epilogue', 'epilogue', None, None, None),
            (91, 96, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (97, 186, 'epilogue', 'epilogue', None, None, None),
            (187, 192, 'epilogue', 'epilogue', None, {'mw_unified_staging': True}, None),
            (193, 480, 'epilogue', 'epilogue', None, None, None),
            (481, 528, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (529, 576, 'epilogue', 'epilogue', None, None, None),
            (577, 624, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': True}, None),
            (625, 672, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_kq_pingpong': None}, None),
            (673, 720, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_kq_pingpong': True}, None),
            (721, 960, 'shared_row', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (961, 1008, 'shared_row', 'epilogue', False, None, {'conv': {'lookahead': 592, 'diet': ['hoist', 'state_from_window', 'unsigned_mod']}}),
            (1009, _UNBOUNDED, 'shared_row', 'epilogue', None, None, None),
        ),
        10: (
            (1, 230, 'epilogue', 'epilogue', None, None, None),
            (231, 240, 'epilogue', 'epilogue', None, {'mw_kq_pingpong': True}, None),
            (241, 640, 'epilogue', 'epilogue', None, None, None),
            (641, 720, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_kq_pingpong': None}, None),
            (721, 880, 'shared_row', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (881, 960, 'shared_row', 'epilogue', None, {'mw_evict_first': 'always', 'mw_weight_lane_tile': False, 'mw_prefix_l2_prefetch': False, 'mw_k_after_inverse': False, 'mw_v_maskless': False, 'mw_u_pad_literal': False}, None),
            (961, 1040, 'shared_row', 'epilogue', False, None, {'conv': {'diet': ['hoist', 'state_from_window', 'unsigned_mod']}}),
            (1041, _UNBOUNDED, 'shared_row', 'epilogue', None, None, None),
        ),
        20: (
            (1, 140, 'epilogue', 'epilogue', None, None, None),
            (141, 160, 'epilogue', 'epilogue', None, {'mw_unified_staging': False}, None),
            (161, 640, 'epilogue', 'epilogue', None, None, None),
            (641, 960, 'shared_row', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (961, 1120, 'shared_row', 'epilogue', False, None, None),
            (1121, 4640, 'shared_row', 'epilogue', None, None, None),
            (4641, 5120, 'shared_row', 'standalone', None, None, None),
            (5121, _UNBOUNDED, 'standalone', 'standalone', None, None, None),
        ),
        24: (
            (1, 120, 'epilogue', 'epilogue', None, None, None),
            (121, 144, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (145, 552, 'epilogue', 'epilogue', None, None, None),
            (553, 576, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (577, 648, 'epilogue', 'epilogue', None, None, None),
            (649, 672, 'epilogue', 'epilogue', None, {'mw_inverse_select_diet': False}, None),
            (673, 696, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_kq_pingpong': True}, None),
            (697, 4224, 'shared_row', 'epilogue', None, None, None),
            (4225, 5376, 'shared_row', 'standalone', None, None, None),
            (5377, _UNBOUNDED, 'standalone', 'standalone', None, None, None),
        ),
        40: (
            (1, 440, 'epilogue', 'epilogue', None, None, None),
            (441, 480, 'epilogue', 'epilogue', None, {'mw_v6': True}, None),
            (481, 600, 'epilogue', 'epilogue', None, None, None),
            (601, 640, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': True, 'mw_kq_pingpong': False}, None),
            (641, 920, 'epilogue', 'epilogue', None, None, None),
            (921, 960, 'epilogue', 'epilogue', None, {'mw_v6': False}, None),
            (961, 1240, 'epilogue', 'epilogue', None, None, None),
            (1241, 1280, 'epilogue', 'epilogue', None, None, {'conv': {'diet': ['hoist', 'state_from_window', 'unsigned_mod']}}),
            (1281, 4480, 'epilogue', 'epilogue', None, None, None),
            (4481, 5120, 'epilogue', 'standalone', None, None, None),
            (5121, _UNBOUNDED, 'standalone', 'standalone', None, None, None),
        ),
        80: (
            (1, 400, 'epilogue', 'epilogue', None, None, None),
            (401, 480, 'epilogue', 'epilogue', None, {'mw_v_maskless': False}, None),
            (481, 560, 'epilogue', 'epilogue', None, None, None),
            (561, 640, 'epilogue', 'epilogue', None, {'mw_kq_pingpong': False}, None),
            (641, 880, 'epilogue', 'epilogue', None, None, None),
            (881, 960, 'epilogue', 'epilogue', None, {'mw_v6': False}, None),
            (961, 1200, 'epilogue', 'epilogue', None, None, None),
            (1201, 1280, 'epilogue', 'epilogue', None, None, {'conv': {'lookahead': 592}}),
            (1281, 3840, 'epilogue', 'epilogue', None, None, None),
            (3841, 6400, 'epilogue', 'standalone', None, None, None),
            (6401, 10240, 'standalone', 'standalone', None, None, None),
            (10241, 12160, 'standalone', 'standalone', True, None, None),
            (12161, _UNBOUNDED, 'standalone', 'standalone', None, None, None),
        ),
    },
    6: {
        6: (
            (1, 18, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (19, 48, 'epilogue', 'epilogue', None, {'mw_weight_lane_tile': True, 'mw_prefix_l2_prefetch': True, 'mw_k_after_inverse': True, 'mw_v_maskless': True, 'mw_u_pad_literal': True, 'mw_v6': True}, None),
            (49, 138, 'epilogue', 'epilogue', None, None, None),
            (139, 144, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (145, 336, 'epilogue', 'epilogue', None, None, None),
            (337, 384, 'epilogue', 'epilogue', None, {'mw_math_tables': False}, None),
            (385, 720, 'epilogue', 'epilogue', None, None, None),
            (721, 768, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_math_tables': False}, None),
            (769, 1488, 'epilogue', 'epilogue', None, None, None),
            (1489, _UNBOUNDED, 'epilogue', 'epilogue', None, {'mw_math_tables': False}, None),
        ),
        10: (
            (1, 20, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (21, 120, 'epilogue', 'epilogue', None, {'mw_weight_lane_tile': True, 'mw_prefix_l2_prefetch': True, 'mw_k_after_inverse': True, 'mw_v_maskless': True, 'mw_u_pad_literal': True, 'mw_v6': True}, None),
            (121, 560, 'epilogue', 'epilogue', None, None, None),
            (561, 640, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (641, 800, 'epilogue', 'epilogue', None, None, None),
            (801, 880, 'epilogue', 'epilogue', None, {'mw_math_tables': False}, None),
            (881, 1040, 'epilogue', 'epilogue', None, None, None),
            (1041, 1120, 'epilogue', 'epilogue', None, {'mw_math_tables': False}, None),
            (1121, _UNBOUNDED, 'epilogue', 'epilogue', False, None, None),
        ),
        20: (
            (1, 80, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (81, 800, 'epilogue', 'epilogue', None, None, None),
            (801, 1120, 'epilogue', 'epilogue', None, {'mw_math_tables': False}, None),
            (1121, 3200, 'epilogue', 'epilogue', False, None, None),
            (3201, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        24: (
            (1, 144, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (145, 552, 'epilogue', 'epilogue', None, None, None),
            (553, 576, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_first_early': 0}, None),
            (577, 744, 'epilogue', 'epilogue', None, None, None),
            (745, 768, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False, 'mw_math_tables': False}, None),
            (769, 1344, 'epilogue', 'epilogue', None, None, None),
            (1345, 1728, 'epilogue', 'epilogue', None, {'mw_math_tables': False}, None),
            (1729, 1920, 'epilogue', 'epilogue', False, None, None),
            (1921, 2112, 'epilogue', 'epilogue', False, None, {'conv': {'min_blocks': 8}}),
            (2113, 2496, 'epilogue', 'epilogue', False, None, None),
            (2497, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        40: (
            (1, 120, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (121, 920, 'epilogue', 'epilogue', None, None, None),
            (921, 1160, 'epilogue', 'epilogue', None, {'mw_math_tables': False}, None),
            (1161, 1240, 'epilogue', 'epilogue', False, None, None),
            (1241, 1280, 'epilogue', 'epilogue', False, None, {'conv': {'lookahead': 592}}),
            (1281, 2560, 'epilogue', 'epilogue', False, None, None),
            (2561, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        80: (
            (1, 1840, 'epilogue', 'epilogue', None, None, None),
            (1841, 2560, 'epilogue', 'epilogue', None, {'mw_evict_first': 'waves'}, None),
            (2561, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
    },
    7: {
        6: (
            (1, 6, 'epilogue', 'epilogue', None, {'kq_full_valid': False}, None),
            (7, 12, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False, 'mw_first_early': 0}, None),
            (13, 48, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (49, 186, 'epilogue', 'epilogue', None, None, None),
            (187, 192, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (193, 1488, 'epilogue', 'epilogue', None, None, None),
            (1489, _UNBOUNDED, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_kq_pingpong': None}, None),
        ),
        10: (
            (1, 10, 'epilogue', 'epilogue', None, {'kq_full_valid': False}, None),
            (11, 20, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False}, None),
            (21, 30, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False, 'mw_first_early': 0}, None),
            (31, 40, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (41, 560, 'epilogue', 'epilogue', None, None, None),
            (561, 640, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_history_waves': 2}, None),
            (641, 1200, 'epilogue', 'epilogue', None, None, None),
            (1201, 1280, 'epilogue', 'epilogue', None, {'mw_kq_pingpong': None}, None),
            (1281, 1520, 'epilogue', 'epilogue', None, None, None),
            (1521, 1600, 'epilogue', 'epilogue', None, {'mw_kq_pingpong': True}, None),
            (1601, 1680, 'epilogue', 'epilogue', None, None, None),
            (1681, 1760, 'epilogue', 'epilogue', None, {'mw_evict_first': 'waves', 'mw_kq_pingpong': True}, None),
            (1761, 1840, 'epilogue', 'epilogue', False, None, {'conv': {'diet': ['hoist', 'unsigned_mod', 'wrap_addr']}}),
            (1841, 1920, 'epilogue', 'epilogue', False, None, None),
            (1921, 3200, 'epilogue', 'epilogue', None, None, None),
            (3201, _UNBOUNDED, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
        ),
        20: (
            (1, 20, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False}, None),
            (21, 40, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (41, 60, 'epilogue', 'epilogue', None, {'kq_full_valid': False}, None),
            (61, 80, 'epilogue', 'epilogue', None, {'mw_v6': False}, None),
            (81, 1120, 'epilogue', 'epilogue', None, None, None),
            (1121, 1280, 'epilogue', 'epilogue', None, {'mw_kq_pingpong': True}, None),
            (1281, 1600, 'epilogue', 'epilogue', None, None, None),
            (1601, 1760, 'epilogue', 'epilogue', None, {'mw_evict_first': 'waves', 'mw_history_waves': 4}, None),
            (1761, 2560, 'epilogue', 'epilogue', None, None, {'conv': {'shape_const': False}}),
            (2561, 3360, 'epilogue', 'epilogue', False, None, None),
            (3361, 3520, 'epilogue', 'epilogue', False, None, {'conv': {'l2state': 'first'}}),
            (3521, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        24: (
            (1, 24, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False}, None),
            (25, 48, 'epilogue', 'epilogue', None, {'kq_full_valid': False}, None),
            (49, 96, 'epilogue', 'epilogue', None, {'mw_v6': False}, None),
            (97, 1344, 'epilogue', 'epilogue', None, None, None),
            (1345, 1536, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (1537, 1728, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_history_waves': 4, 'mw_history_math_warps': True}, None),
            (1729, 2496, 'epilogue', 'epilogue', None, None, {'conv': {'shape_const': False}}),
            (2497, 3072, 'epilogue', 'epilogue', False, None, None),
            (3073, 3264, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (3265, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        40: (
            (1, 200, 'epilogue', 'epilogue', None, None, None),
            (201, 240, 'epilogue', 'epilogue', None, {'mw_unified_staging': True}, None),
            (241, 1240, 'epilogue', 'epilogue', None, None, None),
            (1241, 1280, 'epilogue', 'epilogue', None, {'mw_kq_pingpong': True}, None),
            (1281, 2240, 'epilogue', 'epilogue', None, None, None),
            (2241, 2880, 'epilogue', 'epilogue', None, None, {'conv': {'shape_const': False}}),
            (2881, 3200, 'epilogue', 'epilogue', False, None, {'conv': {'shape_const': False}}),
            (3201, 3520, 'epilogue', 'epilogue', False, None, {'conv': {'taps_early': False}}),
            (3521, 5120, 'epilogue', 'epilogue', None, None, None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        80: (
            (1, 160, 'epilogue', 'epilogue', None, None, None),
            (161, 240, 'epilogue', 'epilogue', None, {'mw_math_tables': True, 'mw_weight_lane_tile': False}, None),
            (241, 1200, 'epilogue', 'epilogue', None, None, None),
            (1201, 1600, 'epilogue', 'epilogue', None, {'mw_kq_pingpong': None}, None),
            (1601, 1680, 'epilogue', 'epilogue', None, None, None),
            (1681, 1760, 'epilogue', 'epilogue', None, {'mw_kq_pingpong': True}, None),
            (1761, 1840, 'epilogue', 'epilogue', False, None, {'conv': {'shape_const': False}}),
            (1841, 1920, 'epilogue', 'epilogue', False, None, {'conv': {'diet': ['hoist', 'state_from_window', 'unsigned_mod']}}),
            (1921, 2000, 'epilogue', 'epilogue', False, None, None),
            (2001, 2080, 'epilogue', 'epilogue', False, None, {'conv': {'l2state': 'normal', 'group': 4, 'diet': ['hoist', 'state_from_window', 'unsigned_mod']}}),
            (2081, 2160, 'epilogue', 'epilogue', False, None, {'conv': {'group': None, 'diet': ['hoist', 'state_from_window', 'unsigned_mod']}}),
            (2161, 2240, 'epilogue', 'epilogue', None, {'mw_unified_staging': False}, None),
            (2241, 2480, 'epilogue', 'epilogue', None, None, None),
            (2481, 2560, 'epilogue', 'epilogue', None, None, {'conv': {'taps_early': False}}),
            (2561, 5120, 'epilogue', 'epilogue', None, None, None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
    },
    8: {
        6: (
            (1, 720, 'epilogue', 'epilogue', None, None, None),
            (721, 768, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (769, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        10: (
            (1, 560, 'epilogue', 'epilogue', None, None, None),
            (561, 640, 'epilogue', 'epilogue', None, {'mw_history_waves': 4, 'mw_v6': False}, None),
            (641, 1200, 'epilogue', 'epilogue', None, None, None),
            (1201, 1280, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (1281, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        20: (
            (1, 620, 'epilogue', 'epilogue', None, None, None),
            (621, 640, 'epilogue', 'epilogue', None, {'mw_v6': False}, None),
            (641, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        24: (
            (1, 1344, 'epilogue', 'epilogue', None, None, None),
            (1345, 1536, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (1537, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        40: (
            (1, 120, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (121, 160, 'epilogue', 'epilogue', None, {'mw_unified_staging': True}, None),
            (161, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        80: (
            (1, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
    },
}
# sm_103 (B300).
GATED_NORM_TABLE_SM103 = {
    1: {
        6: (
            (1, 720, 'shared_row', 'shared_row', None, None, None),
            (721, 768, 'shared_row', 'shared_row', None, {'mw_evict_first': 'always', 'mw_conv_engine': 'regs'}, None),
            (769, 1488, 'shared_row', 'shared_row', None, None, None),
            (1489, _UNBOUNDED, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
        ),
        10: (
            (1, 1200, 'shared_row', 'shared_row', None, None, None),
            (1201, 4800, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
            (4801, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        20: (
            (1, 1120, 'shared_row', 'shared_row', None, None, None),
            (1121, 4640, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
            (4641, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        24: (
            (1, 744, 'shared_row', 'shared_row', None, None, None),
            (745, 768, 'shared_row', 'shared_row', None, {'mw_evict_first': 'always', 'mw_conv_engine': 'regs'}, None),
            (769, 1344, 'shared_row', 'shared_row', None, None, None),
            (1345, 3840, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
            (3841, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        40: (
            (1, 920, 'shared_row', 'shared_row', None, None, None),
            (921, 960, 'shared_row', 'shared_row', None, {'mw_first_early': 0}, None),
            (961, 1240, 'shared_row', 'shared_row', None, None, None),
            (1241, 3200, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
            (3201, 5120, 'shared_row', 'shared_row', False, None, {'conv': {'min_blocks': 4}}),
            (5121, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        80: (
            (1, 1200, 'shared_row', 'shared_row', None, None, None),
            (1201, 3200, 'shared_row', 'shared_row', None, {'mw_conv_engine': 'regs'}, None),
            (3201, 3840, 'shared_row', 'shared_row', False, None, {'conv': {'min_blocks': 4}}),
            (3841, 10240, 'shared_row', 'shared_row', False, None, None),
            (10241, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
    },
    2: {
        6: (
            (1, 1056, 'shared_row', 'shared_row', None, None, None),
            (1057, 1104, 'shared_row', 'shared_row', None, {'mw_evict_first': 'always', 'mw_prefix_l2_prefetch': False}, None),
            (1105, 1152, 'shared_row', 'shared_row', None, None, None),
            (1153, 1200, 'shared_row', 'shared_row', None, {'mw_prefix_l2_prefetch': False}, None),
            (1201, 1536, 'shared_row', 'shared_row', False, None, None),
            (1537, 1632, 'shared_row', 'shared_row', None, None, None),
            (1633, 1920, 'shared_row', 'shared_row', None, {'mw_prefix_l2_prefetch': False}, None),
            (1921, _UNBOUNDED, 'shared_row', 'shared_row', None, None, None),
        ),
        10: (
            (1, 560, 'shared_row', 'shared_row', None, None, None),
            (561, 640, 'shared_row', 'shared_row', None, {'mw_evict_first': 'always'}, None),
            (641, 4640, 'shared_row', 'shared_row', None, None, None),
            (4641, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        20: (
            (1, _UNBOUNDED, 'shared_row', 'shared_row', None, None, None),
        ),
        24: (
            (1, 2880, 'shared_row', 'shared_row', None, None, None),
            (2881, 3072, 'shared_row', 'shared_row', None, {'mw_prefix_l2_prefetch': False}, None),
            (3073, 4416, 'shared_row', 'shared_row', None, None, None),
            (4417, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        40: (
            (1, 7040, 'shared_row', 'shared_row', None, None, None),
            (7041, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        80: (
            (1, 4480, 'shared_row', 'shared_row', None, None, None),
            (4481, 5120, 'shared_row', 'shared_row', False, None, None),
            (5121, 10880, 'shared_row', 'shared_row', None, None, None),
            (10881, 11520, 'standalone', 'shared_row', None, {'mw_evict_first': 'always'}, None),
            (11521, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
    },
    3: {
        6: (
            (1, 36, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (37, 138, 'epilogue', 'epilogue', None, None, None),
            (139, 144, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (145, 480, 'epilogue', 'epilogue', None, None, None),
            (481, 528, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (529, 576, 'epilogue', 'epilogue', True, None, None),
            (577, 624, 'epilogue', 'epilogue', None, None, None),
            (625, 960, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (961, 1008, 'epilogue', 'epilogue', False, None, None),
            (1009, 1056, 'epilogue', 'shared_row', None, None, {'conv': {'taps_ef': True}}),
            (1057, 1200, 'epilogue', 'shared_row', None, None, None),
            (1201, 1248, 'epilogue', 'shared_row', None, None, {'conv': {'taps_early': False}}),
            (1249, 1632, 'epilogue', 'shared_row', None, None, None),
            (1633, 1728, 'epilogue', 'shared_row', None, {'mw_evict_first': 'waves', 'mw_prefix_l2_prefetch': False}, None),
            (1729, 1824, 'epilogue', 'shared_row', None, None, {'conv': {'vec': 4, 'group': 4}}),
            (1825, 2400, 'epilogue', 'shared_row', None, None, None),
            (2401, 2496, 'epilogue', 'shared_row', None, None, {'conv': {'group': 4}}),
            (2497, _UNBOUNDED, 'epilogue', 'shared_row', False, None, {'conv': {'taps_early': False}}),
        ),
        10: (
            (1, 60, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (61, 640, 'epilogue', 'epilogue', None, None, None),
            (641, 880, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (881, 960, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_prefix_l2_prefetch': False}, None),
            (961, 1040, 'epilogue', 'shared_row', False, None, {'conv': {'lookahead': 148}}),
            (1041, 1280, 'epilogue', 'shared_row', None, None, None),
            (1281, 1360, 'epilogue', 'shared_row', False, None, {'conv': {'stage': 'smem', 'taps_early': False, 'lookahead': 148}}),
            (1361, 1440, 'epilogue', 'shared_row', False, None, {'conv': {'stage': 'smem', 'lookahead': 148}}),
            (1441, 1520, 'epilogue', 'shared_row', None, {'mw_evict_first': 'waves', 'mw_v_maskless': True}, None),
            (1521, 1680, 'epilogue', 'shared_row', None, None, None),
            (1681, 1760, 'epilogue', 'shared_row', None, {'mw_evict_first': 'waves', 'mw_prefix_l2_prefetch': False}, None),
            (1761, 2480, 'epilogue', 'shared_row', None, None, None),
            (2481, 2560, 'epilogue', 'shared_row', None, None, {'conv': {'group': 4}}),
            (2561, 3360, 'epilogue', 'shared_row', None, None, None),
            (3361, 3680, 'epilogue', 'shared_row', None, None, {'conv': {'diet': ['unsigned_mod']}}),
            (3681, 3840, 'standalone', 'shared_row', None, None, {'conv': {'diet': ['unsigned_mod']}}),
            (3841, 4000, 'standalone', 'standalone', None, None, {'conv': {'diet': ['wrap_addr']}}),
            (4001, 4160, 'standalone', 'standalone', None, None, None),
            (4161, 4320, 'standalone', 'standalone', None, None, {'conv': {'group': 1, 'taps_ef': True, 'min_blocks': 4}}),
            (4321, _UNBOUNDED, 'standalone', 'standalone', None, {'mw_evict_first': 'waves'}, None),
        ),
        20: (
            (1, 120, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (121, 640, 'epilogue', 'epilogue', None, None, None),
            (641, 960, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (961, 1280, 'epilogue', 'shared_row', None, None, None),
            (1281, 1600, 'shared_row', 'shared_row', None, {'mw_prefix_l2_prefetch': False}, None),
            (1601, 1760, 'epilogue', 'shared_row', None, {'mw_evict_first': 'always', 'mw_prefix_l2_prefetch': False}, None),
            (1761, 3040, 'epilogue', 'shared_row', None, None, None),
            (3041, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        24: (
            (1, 24, 'shared_row', 'epilogue', None, {'mw_conv_engine': 'regs'}, None),
            (25, 72, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (73, 744, 'epilogue', 'epilogue', None, None, None),
            (745, 960, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (961, 1152, 'epilogue', 'epilogue', None, None, None),
            (1153, 1536, 'shared_row', 'epilogue', None, {'mw_evict_first': 'always', 'mw_prefix_l2_prefetch': False}, None),
            (1537, 1728, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (1729, 1920, 'epilogue', 'epilogue', None, None, None),
            (1921, 3072, 'epilogue', 'shared_row', None, None, None),
            (3073, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        40: (
            (1, 40, 'shared_row', 'epilogue', None, {'mw_conv_engine': 'regs'}, None),
            (41, 600, 'epilogue', 'epilogue', None, None, None),
            (601, 640, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (641, 1080, 'epilogue', 'epilogue', None, None, None),
            (1081, 1120, 'epilogue', 'epilogue', None, {'mw_weight_lane_tile': False, 'mw_prefix_l2_prefetch': False, 'mw_k_after_inverse': False, 'mw_v_maskless': False, 'mw_u_pad_literal': False}, None),
            (1121, 1200, 'epilogue', 'epilogue', None, None, None),
            (1201, 1240, 'epilogue', 'epilogue', None, None, {'conv': {'lookahead': 148}}),
            (1241, 1280, 'epilogue', 'shared_row', None, None, {'conv': {'lookahead': 148}}),
            (1281, 1600, 'epilogue', 'shared_row', None, None, None),
            (1601, 1920, 'epilogue', 'shared_row', False, None, {'conv': {'min_blocks': 4}}),
            (1921, 3520, 'standalone', 'shared_row', True, None, None),
            (3521, 3840, 'standalone', 'shared_row', None, {'mw_evict_first': 'waves'}, None),
            (3841, 4800, 'standalone', 'shared_row', None, None, None),
            (4801, 5120, 'standalone', 'shared_row', None, {'mw_evict_first': 'always'}, None),
            (5121, _UNBOUNDED, 'standalone', 'shared_row', None, None, None),
        ),
        80: (
            (1, 160, 'shared_row', 'epilogue', None, {'mw_math_tables': False}, None),
            (161, 1040, 'epilogue', 'epilogue', None, None, None),
            (1041, 1120, 'shared_row', 'epilogue', None, {'mw_unified_staging': False}, None),
            (1121, 1200, 'epilogue', 'epilogue', None, None, None),
            (1201, 1280, 'epilogue', 'shared_row', None, None, {'conv': {'lookahead': 148}}),
            (1281, 1840, 'epilogue', 'shared_row', None, None, None),
            (1841, 2560, 'epilogue', 'shared_row', None, None, {'conv': {'diet': ['hoist', 'state_from_window', 'unsigned_mod']}}),
            (2561, 5120, 'standalone', 'shared_row', True, None, None),
            (5121, 5760, 'standalone', 'shared_row', True, {'mw_evict_first': 'always'}, None),
            (5761, 6400, 'standalone', 'shared_row', True, {'mw_evict_first': 'waves'}, None),
            (6401, 7040, 'standalone', 'standalone', None, None, {'conv': {'l2state': 'normal', 'diet': ['hoist', 'state_from_window', 'wrap_addr']}}),
            (7041, 7680, 'standalone', 'standalone', None, {'mw_evict_first': 'waves'}, None),
            (7681, _UNBOUNDED, 'standalone', 'standalone', None, None, None),
        ),
    },
    4: {
        6: (
            (1, 138, 'epilogue', 'epilogue', None, None, None),
            (139, 144, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (145, 240, 'epilogue', 'epilogue', None, None, None),
            (241, 336, 'shared_row', 'epilogue', None, None, None),
            (337, 384, 'shared_row', 'epilogue', None, {'mw_history_waves': 0}, None),
            (385, 720, 'shared_row', 'epilogue', None, None, None),
            (721, 768, 'shared_row', 'epilogue', None, {'mw_evict_first': 'always', 'mw_first_early': 0, 'mw_unified_staging': True}, None),
            (769, 1488, 'shared_row', 'epilogue', None, None, None),
            (1489, _UNBOUNDED, 'shared_row', 'epilogue', None, {'mw_unified_staging': True, 'mw_prefix_l2_prefetch': False}, None),
        ),
        10: (
            (1, 280, 'epilogue', 'epilogue', None, None, None),
            (281, 560, 'shared_row', 'epilogue', None, None, None),
            (561, 640, 'shared_row', 'epilogue', None, {'mw_weight_lane_tile': False, 'mw_prefix_l2_prefetch': False, 'mw_k_after_inverse': False, 'mw_v_maskless': False, 'mw_u_pad_literal': False}, None),
            (641, 1200, 'shared_row', 'epilogue', None, None, None),
            (1201, 1280, 'shared_row', 'epilogue', None, {'mw_unified_staging': True, 'mw_prefix_l2_prefetch': False, 'mw_kq_pingpong': True}, None),
            (1281, 2480, 'shared_row', 'epilogue', None, None, None),
            (2481, _UNBOUNDED, 'shared_row', 'epilogue', None, {'mw_kq_pingpong': True}, None),
        ),
        20: (
            (1, 280, 'epilogue', 'epilogue', None, None, None),
            (281, 620, 'shared_row', 'epilogue', None, None, None),
            (621, 640, 'shared_row', 'epilogue', None, {'mw_weight_lane_tile': False, 'mw_prefix_l2_prefetch': False, 'mw_k_after_inverse': False, 'mw_v_maskless': False, 'mw_u_pad_literal': False}, None),
            (641, 1120, 'shared_row', 'epilogue', None, None, None),
            (1121, 1280, 'shared_row', 'epilogue', None, {'mw_unified_staging': None, 'mw_prefix_l2_prefetch': False}, None),
            (1281, 3520, 'shared_row', 'epilogue', None, None, None),
            (3521, 3680, 'shared_row', 'epilogue', None, {'mw_first_early': 0, 'mw_kq_pingpong': True}, None),
            (3681, 4160, 'shared_row', 'epilogue', None, None, None),
            (4161, 4320, 'shared_row', 'epilogue', None, {'mw_kq_pingpong': True}, None),
            (4321, 4640, 'shared_row', 'epilogue', None, None, None),
            (4641, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        24: (
            (1, 264, 'epilogue', 'epilogue', None, None, None),
            (265, 1344, 'shared_row', 'epilogue', None, None, None),
            (1345, 1536, 'shared_row', 'epilogue', None, {'mw_unified_staging': True, 'mw_kq_pingpong': True}, None),
            (1537, 2880, 'shared_row', 'epilogue', None, None, None),
            (2881, 4608, 'shared_row', 'epilogue', None, {'mw_first_early': 0, 'mw_kq_pingpong': True}, None),
            (4609, _UNBOUNDED, 'standalone', 'epilogue', None, {'mw_first_early': 0}, None),
        ),
        40: (
            (1, 400, 'epilogue', 'epilogue', None, None, None),
            (401, 480, 'shared_row', 'epilogue', None, {'mw_math_tables': False}, None),
            (481, 600, 'shared_row', 'epilogue', None, None, None),
            (601, 680, 'shared_row', 'epilogue', None, {'mw_history_waves': 4}, None),
            (681, 920, 'shared_row', 'epilogue', None, None, None),
            (921, 960, 'shared_row', 'epilogue', None, {'mw_kq_pingpong': True}, None),
            (961, 1240, 'shared_row', 'epilogue', None, None, None),
            (1241, 1280, 'shared_row', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (1281, 5120, 'shared_row', 'epilogue', None, None, None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        80: (
            (1, 80, 'epilogue', 'epilogue', None, None, None),
            (81, 160, 'shared_row', 'epilogue', None, {'kq_full_valid': False}, None),
            (161, 240, 'epilogue', 'epilogue', None, None, None),
            (241, 320, 'shared_row', 'epilogue', None, {'mw_math_tables': False}, None),
            (321, 1200, 'shared_row', 'epilogue', None, None, None),
            (1201, 1280, 'shared_row', 'epilogue', None, {'mw_k_after_inverse': True}, None),
            (1281, 1840, 'shared_row', 'epilogue', None, None, None),
            (1841, 1920, 'shared_row', 'epilogue', None, {'mw_prefix_l2_prefetch': False}, None),
            (1921, 5120, 'shared_row', 'epilogue', None, None, None),
            (5121, _UNBOUNDED, 'standalone', 'standalone', None, None, None),
        ),
    },
    5: {
        6: (
            (1, 6, 'shared_row', 'epilogue', None, {'mw_history_waves': 0, 'mw_first_early': 0}, None),
            (7, 24, 'epilogue', 'epilogue', None, {'mw_history_waves': 0}, None),
            (25, 66, 'epilogue', 'epilogue', None, None, None),
            (67, 72, 'epilogue', 'epilogue', None, {'mw_weight_lane_tile': True, 'mw_prefix_l2_prefetch': True, 'mw_k_after_inverse': True, 'mw_v_maskless': True, 'mw_u_pad_literal': True, 'mw_v6': True}, None),
            (73, 90, 'epilogue', 'epilogue', None, None, None),
            (91, 96, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (97, 138, 'epilogue', 'epilogue', None, None, None),
            (139, 144, 'epilogue', 'epilogue', None, {'mw_first_early': 0, 'mw_math_tables': True}, None),
            (145, 336, 'epilogue', 'epilogue', None, None, None),
            (337, 384, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_history_waves': 0}, None),
            (385, 720, 'epilogue', 'epilogue', None, None, None),
            (721, 768, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (769, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        10: (
            (1, 10, 'shared_row', 'epilogue', None, {'mw_history_waves': 0, 'mw_first_early': 0}, None),
            (11, 40, 'epilogue', 'epilogue', None, {'mw_history_waves': 0}, None),
            (41, 70, 'epilogue', 'epilogue', None, None, None),
            (71, 120, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (121, 560, 'epilogue', 'epilogue', None, None, None),
            (561, 640, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (641, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        20: (
            (1, 20, 'shared_row', 'epilogue', None, {'mw_history_waves': 0, 'mw_first_early': 0}, None),
            (21, 40, 'epilogue', 'epilogue', None, None, None),
            (41, 60, 'epilogue', 'epilogue', None, {'mw_history_waves': 0}, None),
            (61, 460, 'epilogue', 'epilogue', None, None, None),
            (461, 480, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (481, 620, 'epilogue', 'epilogue', None, None, None),
            (621, 640, 'epilogue', 'epilogue', None, {'mw_math_tables': False}, None),
            (641, 4480, 'epilogue', 'epilogue', None, None, None),
            (4481, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        24: (
            (1, 24, 'shared_row', 'epilogue', None, {'mw_history_waves': 0, 'mw_first_early': 0}, None),
            (25, 48, 'epilogue', 'epilogue', None, None, None),
            (49, 72, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (73, 120, 'epilogue', 'epilogue', None, None, None),
            (121, 144, 'epilogue', 'epilogue', None, {'mw_kq_pingpong': False}, None),
            (145, 552, 'epilogue', 'epilogue', None, None, None),
            (553, 576, 'epilogue', 'epilogue', None, {'mw_first_early': 0, 'mw_unified_staging': False}, None),
            (577, 3840, 'epilogue', 'epilogue', None, None, None),
            (3841, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        40: (
            (1, 40, 'shared_row', 'epilogue', None, {'mw_history_waves': 0}, None),
            (41, 80, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (81, 2240, 'epilogue', 'epilogue', None, None, None),
            (2241, 2560, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (2561, 4160, 'epilogue', 'epilogue', None, None, None),
            (4161, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        80: (
            (1, 80, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (81, 4480, 'epilogue', 'epilogue', None, None, None),
            (4481, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
    },
    6: {
        6: (
            (1, 6, 'epilogue', 'epilogue', None, None, None),
            (7, 24, 'epilogue', 'epilogue', None, {'mw_history_waves': 0, 'mw_kq_pingpong': False}, None),
            (25, 720, 'epilogue', 'epilogue', None, None, None),
            (721, 768, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (769, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        10: (
            (1, 10, 'epilogue', 'epilogue', None, None, None),
            (11, 30, 'epilogue', 'epilogue', None, {'mw_history_waves': 0, 'mw_kq_pingpong': False}, None),
            (31, 560, 'epilogue', 'epilogue', None, None, None),
            (561, 640, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_weight_lane_tile': False, 'mw_prefix_l2_prefetch': False, 'mw_k_after_inverse': False, 'mw_v_maskless': False, 'mw_u_pad_literal': False}, None),
            (641, 2480, 'epilogue', 'epilogue', None, None, None),
            (2481, _UNBOUNDED, 'epilogue', 'epilogue', None, {'mw_math_tables': False}, None),
        ),
        20: (
            (1, 460, 'epilogue', 'epilogue', None, None, None),
            (461, 480, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (481, 2400, 'epilogue', 'epilogue', None, None, None),
            (2401, 2560, 'epilogue', 'epilogue', None, {'mw_math_tables': False}, None),
            (2561, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        24: (
            (1, 744, 'epilogue', 'epilogue', None, None, None),
            (745, 768, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': True}, None),
            (769, 2880, 'epilogue', 'epilogue', None, None, None),
            (2881, 3072, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': True}, None),
            (3073, 4416, 'epilogue', 'epilogue', None, None, None),
            (4417, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        40: (
            (1, 80, 'epilogue', 'epilogue', None, None, None),
            (81, 120, 'epilogue', 'epilogue', None, {'mw_first_early': 0, 'mw_kq_pingpong': False}, None),
            (121, 2240, 'epilogue', 'epilogue', None, None, None),
            (2241, 2560, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': True}, None),
            (2561, 3200, 'epilogue', 'epilogue', None, None, None),
            (3201, 3520, 'epilogue', 'epilogue', None, {'mw_unified_staging': False}, None),
            (3521, 4480, 'epilogue', 'epilogue', None, None, None),
            (4481, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        80: (
            (1, 1200, 'epilogue', 'epilogue', None, None, None),
            (1201, 1280, 'epilogue', 'epilogue', None, {'mw_unified_staging': False}, None),
            (1281, 2480, 'epilogue', 'epilogue', None, None, None),
            (2481, 5120, 'epilogue', 'epilogue', None, {'mw_v6': True}, None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
    },
    7: {
        6: (
            (1, 6, 'epilogue', 'epilogue', None, {'mw_first_early': 0, 'kq_full_valid': False, 'mw_weight_lane_tile': True, 'mw_prefix_l2_prefetch': True, 'mw_k_after_inverse': True, 'mw_v_maskless': True, 'mw_u_pad_literal': True, 'mw_v6': True}, None),
            (7, 12, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False, 'mw_first_early': 0, 'mw_weight_lane_tile': True, 'mw_prefix_l2_prefetch': True, 'mw_k_after_inverse': True, 'mw_v_maskless': True, 'mw_u_pad_literal': True, 'mw_v6': True}, None),
            (13, 18, 'epilogue', 'epilogue', None, {'mw_first_early': 0, 'mw_weight_lane_tile': True, 'mw_prefix_l2_prefetch': True, 'mw_k_after_inverse': True, 'mw_v_maskless': True, 'mw_u_pad_literal': True, 'mw_v6': True}, None),
            (19, 72, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (73, 90, 'epilogue', 'epilogue', None, None, None),
            (91, 144, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False}, None),
            (145, 720, 'epilogue', 'epilogue', None, None, None),
            (721, 768, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (769, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        10: (
            (1, 10, 'shared_row', 'epilogue', None, {'kq_full_valid': False, 'mw_weight_lane_tile': True, 'mw_prefix_l2_prefetch': True, 'mw_k_after_inverse': True, 'mw_v_maskless': True, 'mw_u_pad_literal': True, 'mw_v6': True}, None),
            (11, 20, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False, 'mw_first_early': 0, 'mw_weight_lane_tile': True, 'mw_prefix_l2_prefetch': True, 'mw_k_after_inverse': True, 'mw_v_maskless': True, 'mw_u_pad_literal': True, 'mw_v6': True}, None),
            (21, 80, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (81, 560, 'epilogue', 'epilogue', None, None, None),
            (561, 640, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always', 'mw_first_early': 0}, None),
            (641, 2480, 'epilogue', 'epilogue', None, None, None),
            (2481, _UNBOUNDED, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': True}, None),
        ),
        20: (
            (1, 40, 'shared_row', 'epilogue', None, None, None),
            (41, 80, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (81, 100, 'epilogue', 'epilogue', None, None, None),
            (101, 120, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False}, None),
            (121, 1120, 'epilogue', 'epilogue', None, None, None),
            (1121, 1280, 'epilogue', 'epilogue', None, {'mw_evict_first': 'waves'}, None),
            (1281, 2400, 'epilogue', 'epilogue', None, None, None),
            (2401, 2560, 'epilogue', 'epilogue', None, {'mw_prefix_l2_prefetch': True}, None),
            (2561, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        24: (
            (1, 24, 'shared_row', 'epilogue', None, None, None),
            (25, 48, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False, 'mw_first_early': 0}, None),
            (49, 96, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (97, 120, 'epilogue', 'epilogue', None, None, None),
            (121, 144, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False}, None),
            (145, 5760, 'epilogue', 'epilogue', None, None, None),
            (5761, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        40: (
            (1, 40, 'shared_row', 'epilogue', None, None, None),
            (41, 80, 'shared_row', 'epilogue', None, {'mw_k_after_inverse': True}, None),
            (81, 200, 'epilogue', 'epilogue', None, None, None),
            (201, 240, 'epilogue', 'epilogue', None, {'mw_unified_staging': True}, None),
            (241, 440, 'epilogue', 'epilogue', None, None, None),
            (441, 480, 'epilogue', 'epilogue', None, {'mw_k_after_inverse': False}, None),
            (481, 4800, 'epilogue', 'epilogue', None, None, None),
            (4801, 6080, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False}, None),
            (6081, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
        80: (
            (1, 240, 'epilogue', 'epilogue', None, None, None),
            (241, 320, 'epilogue', 'epilogue', None, {'mw_unified_staging': False}, None),
            (321, 400, 'epilogue', 'epilogue', None, None, None),
            (401, 480, 'epilogue', 'epilogue', None, {'mw_k_after_inverse': False}, None),
            (481, 2480, 'epilogue', 'epilogue', None, None, None),
            (2481, 5120, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False}, None),
            (5121, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
    },
    8: {
        6: (
            (1, 6, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False, 'mw_first_early': 0}, None),
            (7, 48, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (49, 336, 'epilogue', 'epilogue', None, None, None),
            (337, 768, 'epilogue', 'epilogue', None, {'mw_evict_first': 'always'}, None),
            (769, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        10: (
            (1, 80, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (81, 560, 'epilogue', 'epilogue', None, None, None),
            (561, 640, 'epilogue', 'epilogue', None, {'mw_weight_lane_tile': False, 'mw_prefix_l2_prefetch': False, 'mw_k_after_inverse': False, 'mw_v_maskless': False, 'mw_u_pad_literal': False, 'mw_v6': False}, None),
            (641, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        20: (
            (1, 40, 'epilogue', 'epilogue', None, None, None),
            (41, 80, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (81, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        24: (
            (1, 24, 'epilogue', 'epilogue', None, None, None),
            (25, 96, 'epilogue', 'epilogue', None, {'mw_first_early': 0}, None),
            (97, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        40: (
            (1, 80, 'epilogue', 'epilogue', None, None, None),
            (81, 120, 'epilogue', 'epilogue', None, {'mw_kq_unroll': False}, None),
            (121, _UNBOUNDED, 'epilogue', 'epilogue', None, None, None),
        ),
        80: (
            (1, 34560, 'epilogue', 'epilogue', None, None, None),
            (34561, _UNBOUNDED, 'standalone', 'epilogue', None, None, None),
        ),
    },
}
GATED_NORM_TABLE = {
    "sm_100": GATED_NORM_TABLE_SM100,
    "sm_103": GATED_NORM_TABLE_SM103,
}


# The head counts the norm-on rows are kept for (every measured H: H 6 / 24 differ from H 10 / 20 by up to 4 % of post
# in their best norm-on choice); a call takes the nearest on a log scale.
GATED_NORM_HEADS = (6, 10, 20, 24, 40, 80)


def gated_norm_heads(heads):
    """The GATED_NORM_TABLE head count that serves `heads` (nearest on a log scale)."""
    return min(GATED_NORM_HEADS, key=lambda h: abs(math.log(heads / h)))


def gated_norm_row(arch, tokens, heads, items):
    """(lo, hi, placement if fused, placement if separate, family override, knob delta, separate delta) of a norm-on
    call (GATED_NORM_TABLE)."""
    table = GATED_NORM_TABLE[arch][tokens]
    rows = table.get(gated_norm_heads(heads)) or table[tuned_heads(heads)]
    return next(r for r in rows if r[0] <= items <= r[1])


def tuned_heads(heads):
    """The tuned head count whose per-H entries serve `heads`: the nearest on a log scale (H <= 14 -> 10, 15-28 -> 20,
    29-56 -> 40, 57+ -> 80; no integer H is equidistant from two tuned ones)."""
    return min(TUNED_HEADS, key=lambda h: abs(math.log(heads / h)))


def multi_wave_items(arch, tokens, heads, ring_layout="banked"):
    """((lo, hi, fused), ...) of `arch` at T and `heads`, first match wins: the H's own decisions, then fused at the
    shared ranges (or the ring layout's replacement) and separate elsewhere."""
    layout = FUSED_MULTI_WAVE_ITEMS_LAYOUT.get(ring_layout, {}).get(arch, {}).get(tokens)
    if layout is not None:
        return tuple((lo, hi, True) for lo, hi in layout)
    own = FUSED_MULTI_WAVE_ITEMS_BY_H[arch].get(tokens, {}).get(tuned_heads(heads), ())
    return own + tuple((lo, hi, True) for lo, hi in FUSED_MULTI_WAVE_ITEMS_BY_ARCH[arch][tokens])


def multi_wave_knobs(arch, tokens, heads, ring_layout="banked"):
    """((lo, hi, knobs), ...) of `arch` at T and `heads`, first match wins: the H's own knob sets, then the shared
    ones (or the ring layout's replacement); together they cover every item count."""
    layout = FUSED_MULTI_WAVE_KNOBS_LAYOUT.get(ring_layout, {}).get(arch, {}).get(tokens)
    if layout is not None:
        return layout
    own = FUSED_MULTI_WAVE_KNOBS_BY_H[arch].get(tokens, {}).get(tuned_heads(heads), ())
    return own + FUSED_MULTI_WAVE_KNOBS_BY_ARCH[arch][tokens]


def separate_rows(arch, tokens, heads):
    """((first item, Row), ...) of `arch` at T and `heads`, first match wins: the H's own rows, then the shared ones
    (which cover every item count)."""
    own = PORTFOLIOS_BY_H[arch].get(tokens, {}).get(tuned_heads(heads), ())
    rows = PORTFOLIOS[arch][tokens]
    return own + tuple((1 if i == 0 else rows[i - 1].max_items + 1, r) for i, r in enumerate(rows))


def device_arch(device):
    """The table key of `device`: "sm_103" for compute capability 10.3 (B300), else "sm_100" (B200, any other
    device, or no CUDA device). Cached per device index."""
    if not torch.cuda.is_available():
        return "sm_100"
    index = torch.cuda._utils._get_device_index(device, optional=True, allow_cpu=True)
    return "sm_100" if index < 0 else _arch_of_index(index)


@functools.cache
def _arch_of_index(index):
    return "sm_103" if tuple(torch.cuda.get_device_capability(index)) == (10, 3) else "sm_100"


@dataclass(frozen=True)
class Plan:
    fused: bool                # the fused conv + GDP kernel (fused.py), else the separate conv -> GDP pair
    conv: Mapping              # separate: run_conv keywords (read-only)
    gdp: Mapping               # separate: run_gdp options (read-only)
    knobs: tuple = ()          # fused: tuning knobs ((name, value), ...; FUSED_MULTI_WAVE_KNOBS_*)
    gated_norm: str | None = None   # norm-on calls: "standalone" or the epilogue implementation (gated_norm.PLACEMENTS)


_PLANS = {}     # (T, B, H, arch, fused, ring_layout, gated_norm) -> Plan; one entry per distinct call shape


def select_kernels(tokens, batch_size, heads, device, *, fused=None, ring_layout="banked", gated_norm=None):
    """The kernels for one call on `device`'s tables. fused: None = the tables' choice (multi_wave_items); False =
    the separate pair (separate_rows); True = the fused kernel at any T and batch (multi_wave_knobs). gated_norm: None
    (no norm), True (the norm-off plan plus the GATED_NORM_TABLE row: its family override unless `fused` is given, the
    running family's placement, its fused knob delta) or a placement name forcing the placement (family and knobs as
    with True).
    Plans are memoized per (T, B, H, arch, fused, ring_layout, gated_norm) and read-only."""
    arch = device_arch(device)
    key = (tokens, batch_size, heads, arch, fused, ring_layout, gated_norm)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _PLANS[key] = _select(arch, tokens, batch_size, heads, fused, ring_layout, gated_norm)
    return plan


def _select(arch, tokens, batch_size, heads, fused, ring_layout, gated_norm=None):
    if tokens not in PORTFOLIOS[arch]:
        raise ValueError("T must be 1..8")
    items = batch_size * heads
    row = None
    if gated_norm is not None:
        row = gated_norm_row(arch, tokens, heads, items)
        if fused is None:
            fused = row[4]          # the family override, or None: the norm-off decision below
    if fused is None:
        fused = next((f for lo, hi, f in multi_wave_items(arch, tokens, heads, ring_layout) if lo <= items <= hi),
                     False)
    placement = None
    if gated_norm is not None:
        placement = (row[2] if fused else row[3]) if gated_norm is True else gated_norm
    if fused:
        ranges = multi_wave_knobs(arch, tokens, heads, ring_layout)
        knobs = next((k for lo, hi, k in ranges if lo <= items <= hi), None)
        if knobs is None:
            raise LookupError(f"no fused knob set for {arch} T{tokens} B{batch_size} H{heads}")
        if row is not None and row[5]:
            knobs = {**knobs, **row[5]}         # the norm-on knob changes (GATED_NORM_TABLE)
        return Plan(True, MappingProxyType({}), MappingProxyType({}), tuple(sorted(knobs.items())), placement)
    srow = next((r for lo, r in separate_rows(arch, tokens, heads) if lo <= items <= r.max_items), None)
    if srow is None:
        raise LookupError(f"no separate row for {arch} T{tokens} B{batch_size} H{heads}")
    conv, gdp = dict(srow.conv), dict(srow.gdp)
    if row is not None and row[6]:
        conv.update(row[6].get("conv", {}))     # the norm-on separate delta (GATED_NORM_TABLE)
        gdp.update(row[6].get("gdp", {}))
    return Plan(False, MappingProxyType(conv), MappingProxyType(gdp), (), placement)
