# AGENTS.md

This file describes project conventions for automated agents contributing to `tsdm`.

Before modifying files, read and follow all applicable directory-specific `AGENTS.md`
files along the path to those files.

## Project snapshot

- **Language**: Python
- **Packaging**: `pyproject\.toml` (PEP 621)
- **Target runtime**: Python `>=3.15` on Linux

## Code Style

- Prefer `match` statements over long `if-elif-else` when applicable.
- avoid deeply nested if-else blocks
- Use f-strings for string formatting.
- Prefer `list`/`dict`/`set` comprehensions over `for` loops and `map`/`filter` constructs.
- Use context managers (`with` statements) for resource management (e.g., file handling, database connections).

When using PascalCase, preserving the original capitalization of acronyms. Insert an underscore between consecutive
terms whenever the preceding term ends in an uppercase letter.

## Type hinting policy

### Annotation style

- Use `pyrefly` as the primary type checker and `ty` as the fallback.
- Use Python 3.12+ annotation syntax:
  - Use `type Alias = ...` instead of `Alias: TypeAlias = ...`.
  - Use `collections.abc` members instead of `typing` equivalents (`Iterable`, `Sequence`, `Mapping`, etc.)
  - Use builtin generics: `list[int]`, `dict[str, int]`, etc. instead of `List[int]`, `Dict[...]`, etc.
  - Use `T | U` instead of `Union[T, U]` (exceptions apply to `Optional[T]`)
- Prefer loose types for function parameters:
  - If a function argument expects a list-like input, prefer `Sequence[T]` over `list[T]`.
  - If a function argument expects a dict-like input, prefer `Mapping[K, V]` over `dict[K, V]`.
  - If a function argument expects a set-like input, prefer `AbstractSet[T]` over `set[T]`.
  - Use `MutableSequence[T]`/`MutableMapping[K, V]`/`MutableSet[T]` only when mutation is required.
- Prefer precise types for return values:
  - If a function returns a list, use `list[T]` instead of `Sequence[T]`.
  - Avoid returning `Union` type, except for `Optional[T]` and `@overload` implementations.
  - Abstract base classes should return general types (e.g., `Sequence[T]`), while concrete implementations should
    return specific types (e.g., `list[T]`).
- avoid returning `typing.Self` from classmethod constructors; prefer returning the concrete type.

## Function signatures

- If a parameter name is not semantically meaningful prefer `POSITION_ONLY` parameters (use `/`).
- Avoid `POSITIONAL_OR_KEYWORD` parameters for the most part. Limit their use to at most `2` parameters per function.
- If a function expects `*args`, then no `POSITIONAL_OR_KEYWORD` arguments are allowed.
- Additional parameters should generally be `KEYWORD_ONLY` (use `*`).

## Formatting and linting

- Keep code compatible with the configured tooling in `pyproject.toml`, including Ruff, Pyrefly, ty, and Pylint.
- Match existing project formatting (line length, imports, quotes) and do not introduce conflicting style rules.

## Docstrings

- documentation is compibled with `zensical` and requires markdown syntax.
- Docstrings follow Google style; document invariants and edge cases.
- Prefer raw docstrings (`r"""..."""`) by default.
- Use Unicode characters in latex formulas in docstrings to improve readability. so $ℝ$ rather than $\mathbb{R}$, $ϕ$
  rather that $\phi$, $∑$ rather than $\sum$, etc. This includes super- and subscripts, e.g. $xᵢⱼ$ rather than $x_{ij}$
  and $f⁻¹$ rather than $f^{-1}$.
- Keep single line equations to a single line `$$ <eq> $$` rather than `$$\n <eq>\n $$`
- Use `$$\begin{aligned}\n <eq>\n \end{aligned}$$` for multiline equations, rather than
  `$$\n\begin{aligned}\n <eq>\n \end{aligned}\n$$`
- Equations shouldn't have a trailing dot.

## Testing

### Conventions

- Mocking is discouraged. Avoid `unittest.mock` (`Mock`, `MagicMock`, `patch`) and monkeypatching when real
  components or fixtures can exercise the behavior.
- Prefer small, deterministic inputs, real components, and pytest fixtures. Use temporary files and directories
  for filesystem tests, and context managers or fixture teardown to close resources.
- Assert observable results and state rather than mocked call counts or private implementation details.
- Keep `assert` statements on one line. Assign longer expressions to variables such as `actual` or `expected`
  and keep short expressions inline. Prefer assigning a function result to a variable before indexing it.
- Use `UPPER_SNAKE_CASE` for constants defined on test classes, including static inputs and expected results.
- For named test cases, pass the mapping directly to `pytest.mark.parametrize`, for example
  `@pytest.mark.parametrize("case", TABLE_FACTORIES)`. Use descriptive string keys as case IDs and look up the
  value inside the test with `factory = TABLE_FACTORIES[case]`.

### Running tests, formatting, and linting

- Use `uv run <tool>` for all project-local Python commands, including `python`, `pytest`, and `ruff`.
- Run `uv run pyrefly check` for type checking. Use `uv run ty check` when Pyrefly is unavailable.
- Do not use `pytest-xdist`. It does not pin workers to CPUs, so PyTorch and BLAS threads oversubscribe the CPU, which
  can make tests slower. See <https://github.com/pytest-dev/pytest-xdist/issues/1479>.
- To run tests in parallel, start separate `pytest` processes for disjoint test files and pin each one to its own CPUs:
  `OMP_NUM_THREADS=4 timeout 30s taskset -c 0-3 uv run pytest <tests>`

## Shell commands and approvals

- Run read-only inspection commands separately rather than combining them with
  `;`, `&&`, or other shell composition when there is no dependency between them.
- In particular, run `sed -n`, `rg -n`, `rg --files`, and read-only `git`
  commands such as `git diff`, `git status`, `git log`, and `git show`
  as individual commands.
- These commands are already permitted by the execution policy. Do not request elevated permissions or additional
  approval for them.
- Only combine commands when their execution genuinely depends on the previous command succeeding.
- If `apply_patch` is failing, try `git apply` or `patch` as fallbacks.

## Simplicity through invariants

- Prefer stronger invariants over additional conditional logic. Establish and validate them as early as possible, make
  invalid states unrepresentable where practical, and avoid rechecking established invariants.
- Document nontrivial invariants in a dedicated `Invariants:` section of the class docstring. Use local comments where
  reliance on an invariant is nonobvious.
- Normalize equivalent configurations into a canonical internal representation. Avoid redundant state and keep
  mathematical semantics independent of storage representations.
- Prefer general algorithms that naturally handle boundary and degenerate cases over explicit special-case branches.
- Address problems at their source rather than compensating for their symptoms through workarounds.
- Reduce complexity by eliminating unnecessary logic, state, and abstractions, rather than redistributing complexity
  across additional helpers or classes. Evaluate simplifications by their effect on total implementation complexity.

## Python: Idiomatic validation

Prefer Python constructs that simultaneously perform an operation
and validate its preconditions, rather than separating validation
from the operation.

- Use iterable unpacking to enforce cardinality constraints.
- Use `zip(..., strict=True)` to enforce equal lengths.
- Use direct dictionary access when a key must exist.
- Prefer naturally raised exceptions over redundant explicit checks
  when the exception type is appropriate and a custom message is
  unnecessary.

For example, for singleton cardinality validation, prefer bracket-style unpacking

```python
[x] = sequence
```

over

```python
if len(sequence) > 1:
    raise ValueError
size = next(iter(sequence), 1)
```

Treat implicit validation through language semantics as intentional,
idiomatic Python, not as missing error handling. Do not introduce
redundant explicit validation when refactoring such code.
