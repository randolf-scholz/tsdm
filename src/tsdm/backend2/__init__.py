r"""Select a numerical namespace from a native array.

`array_namespace(x)` provides a common interface for NumPy arrays, PyTorch
tensors, pandas and Polars series, and PyArrow arrays. It selects a backend
lazily and keeps values in their native representation.

The common interface includes `full_like`, `zeros_like`, and `ones_like`.
They accept dtype attributes such as `xp.int16` and `xp.bool` and preserve
the input dtype by default. The pandas, Polars, and PyArrow namespaces
expose their supported Array API dtypes through `DataType`.

The `is_null` kernel identifies
stored nulls and returns all false for ordinary NumPy arrays and PyTorch
tensors. For pandas, null detection follows the dtype's representation.
For example, NumPy-backed float series store missing values as NaNs.

`equals` compares whole arrays and returns a Python bool. Matching nulls
compare equal. Set `equal_nan=True` to also match NaNs in numerical arrays.
Series and Arrow arrays apply their native metadata rules. See the
[equality table][tsdm.backend2.protocols.ArrayEqualityProto].
The `nanmax` extension reduces the entire input, skipping NaNs. NumPy and
PyTorch return zero-dimensional arrays. The series and Arrow backends return
their native reduction scalars and retain their native handling of nulls.

Example:
    Given a supported numeric array `x`, divide it by its maximum absolute value.

    ```python
    from tsdm.backend2 import array_namespace

    xp = array_namespace(x)
    normalized = x / xp.nanmax(xp.abs(x))
    ```

For NumPy and PyTorch, `array_namespace_full(x)` also exposes the Array API
operations supplied by `array-api-compat`.

Todo:
    Extend the common interface with `where`, `clip`, `cast`, `true_like`,
    `false_like`, `nanmin`, `nanmean`, and `nanstd`.
"""

__all__ = ["array_namespace", "array_namespace_full"]

from .kernels import array_namespace, array_namespace_full
