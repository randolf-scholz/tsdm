# Backend kernel conventions

Follow the broadcasting contract in [protocols.py](protocols.py). Pandas
aligns Series operands by label when broadcasting to an index, including
length-one Series. Broadcasting to a shape tuple repeats singletons by
length.

When testing kernels across backends, use matching pandas indexes for cases
that test values or dtypes. Use explicit labels and expected indexes for
pandas alignment cases. Use a scalar when every selected position should
receive the same value.
