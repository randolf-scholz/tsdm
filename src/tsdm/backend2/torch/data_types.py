r"""Native numeric and boolean dtypes exposed by the PyTorch backend."""

__all__ = [
    "bool",
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float16", "float32", "float64",
    "complex32", "complex64", "complex128",
    # aliases
    "i8", "i16", "i32", "i64",
    "u8", "u16", "u32", "u64",
    "f16", "f32", "f64",
    "c32", "c64", "c128",
    # extra
    "bfloat16",
]  # fmt: skip

import torch

# Array API default types
bool = torch.bool  # ruff: ignore[A001]
int8 = i8 = torch.int8
int16 = i16 = torch.int16
int32 = i32 = torch.int32
int64 = i64 = torch.int64
uint8 = u8 = torch.uint8
uint16 = u16 = torch.uint16
uint32 = u32 = torch.uint32
uint64 = u64 = torch.uint64
float16 = f16 = torch.float16
float32 = f32 = torch.float32
float64 = f64 = torch.float64
complex32 = c32 = torch.complex32
complex64 = c64 = torch.complex64
complex128 = c128 = torch.complex128

# extra
bfloat16 = torch.bfloat16
