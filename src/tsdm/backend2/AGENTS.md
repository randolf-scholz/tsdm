# Backend kernel conventions

Limit implementations and tests to the dtypes registered in the relevant
backend's `DataTypes` registry.

For pandas, use NumPy operations only on Series with NumPy-backed dtypes,
including nullable NumPy dtypes. Use native Arrow operations on Arrow-backed
Series to keep their values in Arrow storage.

Follow the broadcasting contract in [protocols.py](abstract.py). Pandas
aligns Series operands by label when broadcasting to an index, including
length-one Series. Broadcasting to a shape tuple repeats singletons by
length.

When testing kernels across backends, use matching pandas indexes for cases
that test values or dtypes. Use explicit labels and expected indexes for
pandas alignment cases. Use a scalar when every selected position should
receive the same value.

- Use the `ArrayAPI_` prefix if and only if a protocol describes a fragment
  of the Python Array API standard.
