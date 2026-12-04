r"""Native numeric and boolean dtypes exposed by the PyTorch backend."""

__all__ = [
    "bool",
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float16", "bfloat16", "float32", "float64",
    "complex32", "complex64", "complex128",
]  # fmt: skip

import torch

# Array API default types
bool = torch.bool  # ruff: ignore[A001]
int8 = torch.int8
int16 = torch.int16
int32 = torch.int32
int64 = torch.int64
uint8 = torch.uint8
uint16 = torch.uint16
uint32 = torch.uint32
uint64 = torch.uint64
float16 = torch.float16
bfloat16 = torch.bfloat16
float32 = torch.float32
float64 = torch.float64
complex32 = torch.complex32
complex64 = torch.complex64
complex128 = torch.complex128
