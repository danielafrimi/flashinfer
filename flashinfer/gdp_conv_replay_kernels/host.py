# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side launch policy and input checks shared by the conv, the replay GDP and the fused kernel."""
from __future__ import annotations

import torch

from .conv_math import C_HEAD, WIDTH

SLOTS_PER_SM = 4


def resident_slots(device):
    """CTA slots resident at once on `device` at the serving occupancy (4 per SM)."""
    return SLOTS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count


def compile_arch(capability):
    """The GPU architecture the kernels compile for: sm_103a on (10, 3) (B300), else sm_100a."""
    return "sm_103a" if tuple(capability) == (10, 3) else "sm_100a"


def is_aligned_strided(tensor):
    """Last stride 1; every other stride and the base 16-B aligned."""
    elem_bytes = tensor.element_size()
    return (tensor.stride(-1) == 1 and tensor.data_ptr() % 16 == 0
            and all((stride * elem_bytes) % 16 == 0 for stride in tensor.stride()[:-1]))


def slot_block(tensor):
    """Elements of one slot (line) of a pool tensor: the product of its shape after dim 0."""
    n = 1
    for size in tensor.shape[1:]:
        n *= int(size)
    return n


def is_slot_dense(tensor):
    """The pool-tensor layout every kernel accepts (conv_state, state, k_ring, u_ring, g_ring): each slot's block is
    dense in the tensor's shape (tensor[0] contiguous), and the slot (dim-0) stride is any multiple of 16 B that is at
    least the block, so slots do not overlap. A dense tensor (stride = the block) and a single slot are accepted at any
    block size. The base is 16-B aligned. Strides are independent per tensor, e.g. views of vLLM's [blocks, page]
    mamba pages or of TRT-LLM's [layers, blocks, ssm | conv] pool."""
    if tensor.dim() < 2 or tensor.shape[0] == 0 or tensor.data_ptr() % 16 or not tensor[0].is_contiguous():
        return False
    if tensor.shape[0] == 1 or tensor.stride(0) == slot_block(tensor):
        return True
    stride = tensor.stride(0)
    return stride >= slot_block(tensor) and (stride * tensor.element_size()) % 16 == 0


def slot_stride(tensor):
    """The slot stride (elements) a kernel compiles in for a slot-dense pool tensor: None when the tensor is dense
    (stride = the block, or a single slot), which keeps the dense address math, else tensor.stride(0)."""
    if tensor.shape[0] <= 1 or tensor.stride(0) == slot_block(tensor):
        return None
    return int(tensor.stride(0))


def check_conv_inputs(x, conv_weight, conv_state, tokens, heads):
    """The conv's inputs, shared by every path: x a BF16 [B*T, >= 704H] view with unit channel stride and 16-B aligned
    rows, conv_weight contiguous BF16 [704H, 4], conv_state a slot-dense BF16 ring [lines, R_c >= T + 2, 704H]."""
    channels = C_HEAD * heads
    if x.dim() != 2 or x.shape[1] < channels or x.stride(1) != 1 or x.dtype != torch.bfloat16 \
            or (x.stride(0) * 2) % 16 or x.data_ptr() % 16:
        raise ValueError("x must be a [B*T, >=704H] BF16 view with unit channel stride and 16-B aligned rows")
    if conv_weight.shape != (channels, WIDTH) or not conv_weight.is_contiguous() or conv_weight.dtype != torch.bfloat16:
        raise ValueError("conv_weight must be contiguous BF16 [704H, 4]")
    if conv_state.dim() != 3 or conv_state.shape[1] < tokens + WIDTH - 2 or conv_state.shape[2] != channels \
            or not is_slot_dense(conv_state) or conv_state.dtype != torch.bfloat16:
        raise ValueError("conv_state must be a slot-dense BF16 ring [lines, R_c >= T + 2, 704H] (each line contiguous, "
                         "16-B line stride and base)")
    if not all(t.is_cuda and t.device == x.device for t in (x, conv_weight, conv_state)):
        raise ValueError("all tensors must share a CUDA device")


def check_gdp_tensors(batch_size, heads, state, state_indices, out, fresh_u, k_ring, u_ring, g_ring, hist_len, base,
                      valid_len, seed, *, flush_min, tokens=8, write_fresh_u=True, state_dtypes=("float16",)):
    """The replay state, rings and metadata: dtypes, shapes, layouts, one device, sm_100 / sm_103. The pool tensors
    (state, k_ring, u_ring, g_ring) must be slot-dense (is_slot_dense: any 16-B multiple slot stride), the others
    contiguous; fresh_u may have any strides when write_fresh_u is False (it is never written). state_dtypes: the
    checkpoint dtypes the kernel accepts. Returns the device capability."""
    ring_slots = k_ring.shape[2]
    if out.shape[1] != tokens or out.shape[3] != 64 or ring_slots < 8 + 2 * tokens or not 1 <= flush_min <= 9 \
            or flush_min + tokens - 1 > 16:
        raise ValueError(f"requires out [B, T, H, 64], R >= 8 + 2T = {8 + 2 * tokens} (got {ring_slots}), "
                         "1 <= flush_min <= 9, flush_min + T - 1 <= 16")
    pool = state.shape[0]
    tensors = (state, state_indices, out, fresh_u, k_ring, u_ring, g_ring, hist_len, base, valid_len, seed)
    state_dtype = state.dtype if str(state.dtype).removeprefix("torch.") in state_dtypes else torch.float16
    dtypes = (state_dtype, torch.int32, torch.bfloat16, torch.float32,
              torch.float16, torch.float16, torch.float32, torch.int32, torch.int32, torch.int32, torch.int64)
    shapes = ((pool, heads, 64, 128), (batch_size,), (batch_size, tokens, heads, 64),
              (batch_size, tokens, heads, 3, 64), (pool, heads, ring_slots, 3, 128), (pool, heads, ring_slots, 3, 64),
              (pool, heads, ring_slots), (batch_size,), (batch_size,), (batch_size,), (1,))
    for tensor, dtype, shape in zip(tensors, dtypes, shapes, strict=True):
        pooled = any(tensor is t for t in (state, k_ring, u_ring, g_ring))
        if pooled:
            dense = tuple(tensor.shape) == shape and is_slot_dense(tensor)
        else:
            dense = tensor.is_contiguous() or (tensor is fresh_u and not write_fresh_u)
        if tensor.dtype != dtype or tuple(tensor.shape) != shape or not tensor.is_cuda or not dense:
            layout = "slot-dense (each slot contiguous, 16-B slot stride and base)" if pooled else "contiguous"
            raise ValueError(f"expected {layout} CUDA {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)} "
                             f"stride {tuple(tensor.stride())}")
        if tensor.device != out.device:
            raise ValueError("all tensors must share a CUDA device")
    capability = torch.cuda.get_device_capability(out.device)
    if capability not in ((10, 0), (10, 3)):
        raise ValueError("B200/B300 required")
    return capability


def ffi_views(tensors):
    """The compile-time views of `tensors` for a TVM-FFI build (compile_ffi): static layouts as from_dlpack gives them,
    16-B assumed alignment."""
    from cutlass.cute.runtime import from_dlpack
    return [from_dlpack(t, assumed_align=16, enable_tvm_ffi=True) for t in tensors]


def env_stream():
    """The stream placeholder of a TVM-FFI build whose tensors give the stream: the call takes no stream argument and
    launches on the current torch stream of the tensors' device (TVMFFIEnvGetStream)."""
    from cutlass.cute.runtime import make_fake_stream
    return make_fake_stream(use_tvm_ffi_env_stream=True)


def compile_ffi(kernel, arch, *args):
    """cute.compile for `arch` with TVM-FFI (--enable-tvm-ffi): the compiled function takes torch tensors, Python ints /
    floats (Int32 / Float32) and int pointers directly and checks every tensor's dtype, shape, strides, 16-B alignment
    and device in its compiled wrapper (ValueError / TypeError before anything is launched). Only the host wrapper
    differs from a plain build; the kernel is the same (tools/sass_build.py builds this form)."""
    import cutlass.cute as cute
    return cute.compile[cute.GPUArch(arch), cute.EnableTVMFFI(True)](kernel, *args)


def stream_of(device):
    """The current torch stream of `device` as a CUstream."""
    import cuda.bindings.driver as cuda
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


def check_gated_norm(gated_norm, rows, heads, device):
    """The op's gated_norm=(z, weight, eps) (gated_norm.py): z BF16 [rows, 64 H] with unit column stride and a 16-B
    aligned base and row stride (a column window of the in_proj output), weight contiguous BF16 [64 H] 16-B aligned,
    eps a finite float >= 0. Returns ((z, weight), float(eps)); raises ValueError otherwise."""
    try:
        z, weight, eps = gated_norm
    except (TypeError, ValueError):
        raise ValueError("gated_norm must be (z, weight, eps)") from None
    if not isinstance(z, torch.Tensor) or z.dtype != torch.bfloat16 or tuple(z.shape) != (rows, 64 * heads) \
            or not is_aligned_strided(z) or z.device != device:
        raise ValueError(f"gated_norm z must be a BF16 [B*T, 64*H] = [{rows}, {64 * heads}] view on the op's device "
                         "with unit column stride and a 16-B aligned base and row stride")
    if not isinstance(weight, torch.Tensor) or weight.dtype != torch.bfloat16 or tuple(weight.shape) != (64 * heads,) \
            or not weight.is_contiguous() or weight.data_ptr() % 16 or weight.device != device:
        raise ValueError(f"gated_norm weight must be a contiguous, 16-B aligned BF16 [{64 * heads}] tensor on the "
                         "op's device")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not 0.0 <= float(eps) < float("inf"):
        raise ValueError("gated_norm eps must be a finite float >= 0")
    return (z, weight), float(eps)


def norm_tensors(gated_norm):
    """The tensors a compiled kernel takes for the op's gated_norm (after its scalars): (z, weight), or () when off."""
    return () if gated_norm is None else tuple(gated_norm[:2])
