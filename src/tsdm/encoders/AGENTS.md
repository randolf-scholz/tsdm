# Instructions for implementing encoders

## Architecture

Encoders follow the protocols defined in `src/tsdm/encoders/abstract.py`.

There are two main base classes:

- `StaticEncoder`: for encoders that do not require fitting.
- `FittableEncoder`: for encoders that require fitting.

Encoders are generally implemented as dataclasses. Exceptions include Torch-native encoders implemented as `nn.Module`
and other cases where dataclasses are unsuitable.

## Parameter categories and initialization

Distinguish three categories of encoder parameters:

- **Input parameters:** supplied by the caller during initialization.
- **Dependent parameters:** derived from input parameters during `__init__` or `__post_init__`.
- **Fitted parameters:** determined from data during `fit`, typically initialized to `None` or `UNDEFINED`.

For dataclass-based encoders:

- Declare dependent fields with `field(init=False)`, without default values.
- Fitted fields must have a default value for factory (typically `None` or `UNDEFINED`).
- Use `InitVar` for initialization arguments that do not need to be retained.
- Group fields by parameter category.
- Avoid storing redundant information that can be derived inexpensively from existing fields.

Validate configuration and establish configuration-dependent invariants during initialization.

## Fitted-state invariants

Fitting establishes both fitted parameters and the contract under which subsequent transformations operate.

- Assume inputs to `encode` conform to the schema and domain established during `fit`.
- Assume inputs to `decode` conform to the output schema of `encode`.
- Establish data-dependent invariants during `fit` and exploit them during subsequent transformations.
- Determine data-dependent computational strategies during fitting rather than rediscovering them during each
  transformation.
- Distinguish schema and domain invariants from sample-specific properties such as sample count, missing-value patterns,
  and observed value ranges.

For example, if `is_integer_dtype(x.dtype)` holds during `fit`, subsequent calls to `encode` may assume integer-valued
input with the corresponding dtype.

Document nontrivial configuration and fitted-state invariants in a dedicated `Invariants:` section of the class
docstring. Use Markdown bullets with one invariant per bullet. A bullet may start with a subject label in the form
`- subject: description` when the label helps readers scan the section. Use inline code for field and parameter names.
For invariants that relate several subjects, either list them in one label or state the relationship directly.

```text
Invariants:
    - `indices`: Cut positions are nondecreasing. Repeated positions give empty pieces.
    - Each cut lies between zero and the length of `array` along `axis`, inclusive.
```

Use local comments where reliance on an invariant is nonobvious.

## Encoding and decoding

`encode` and `decode` are computational methods, not validation boundaries.

- Perform minimal to no input validation during encoding and decoding. Do not recheck preconditions already established
  during initialization or fitting.
- Move reusable computations and decisions to initialization or fitting where appropriate.
- Retain numerical safeguards that genuinely depend on the values being processed.
- Separate mathematical operations from container-specific bookkeeping and metadata restoration.
- Avoid mutating fitted parameters or changing the output schema during transformation.
- Preserve relevant metadata, such as dtype, index, column names, and device, according to the encoder's contract.

## Invertibility

Encoders are expected to be lossless, up to numerical precision.

- **Left-invertibility is required:** `decode(encode(x)) == x` for all admissible inputs `x`, subject to numerical
  error.
- **Right-invertibility is not required:** `encode(decode(y)) == y` need not hold for arbitrary encoded inputs `y`.
- Lossy encoders are exceptions and must explicitly document their loss of information and reconstruction guarantees.
- Document any restrictions on the input domain necessary to guarantee left-invertibility.

Do not silently introduce rounding, clipping, or other corrections merely to make round-trip tests pass.

## Testing

Test encoders according to their documented contracts and invariants.

- Test initialization and fitting separately from transformation.
- Test encoding on data distinct from the fitting data but conforming to the same schema.
- Test left-invertibility using appropriate equality relations and numerical tolerances.
- Test preservation of relevant metadata.
- Test repeated transformations without changes to the fitted state.
- Test boundary and degenerate cases within the supported domain.

Do not introduce defensive validation into computational methods solely to accommodate tests that violate established
preconditions.
