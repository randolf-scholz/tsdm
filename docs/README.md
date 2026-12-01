# Building documentation

Run these commands from the repository root:

- `just docs::build` (or `just docs::make`) builds the Zensical site in
  `docs/build/site` with strict validation.
- `just docs::build --clean` clears the Zensical cache before building.
- `just docs::clean` removes `docs/build`, including staged sources and the site.

From this directory, omit the `docs::` prefix. The build commands accept extra
arguments for Zensical.

Authored pages and their attachments live in `content/`. The build runs
`prepare_sources.py`, which copies that directory recursively into `build/sources/`,
stages static files, and generates API reference Markdown and `reference/SUMMARY.md`
navigation from the Python source. It reads the staging path from `docs_dir` in
`zensical.toml`. Each run replaces the staged sources so renamed or deleted pages
do not linger. Zensical renders those sources into `build/site/` and reuses its
cache during normal builds.

The home, contributing, and license pages in `content/` are relative symlinks:
`README.md` → `../../README.md`, `CONTRIBUTING.md` → `../../CONTRIBUTING.md`,
and `LICENSE.md` → `../../LICENSE`. Edit the root files to update these pages.
Staging follows the symlinks and copies their contents without rewriting links.
Technical notes live in `content/notes/`.

Browser files live in `static/`: stylesheets in `static/css/` and MathJax
configuration in `static/mathjax_config.js`. The build copies the entire
directory into `build/sources/static/`, preserving its layout. Local static paths
in `zensical.toml` also exist relative to this directory before building.
HTML templates live separately in `templates/`. Zensical loads them directly;
they are not copied into the site sources.

To publish an image or downloadable document, place it under `content/assets/`
and link it from a page. This README contains maintainer instructions and is not
copied into the site.

## Supported Markdown

Replace `<optional title>` with your own text. For the default title, omit the
placeholder and any quotes around it.

### Google-style docstring sections

mkdocstrings uses Griffe to parse Google-style docstrings. Leave a blank line
before each section and indent its body by four spaces, starting on the next
line. Write entries such as `arg1: Description.` directly, without list markers.
See the [Griffe section reference](https://mkdocstrings.github.io/griffe/reference/docstrings/#google-style)
and the [mkdocstrings Python rendering options](https://mkdocstrings.github.io/python/usage/configuration/docstrings/).

```text
Args: <optional title>
    arg1: The input value.
    arg2: The fallback value.

Other Parameters: <optional title>
    timeout (float): The timeout in seconds.

Type Parameters: <optional title>
    T: The type of the input value.

Attributes: <optional title>
    count (int): The number of items processed.

Returns: <optional title>
    int: The number of items processed.

Yields: <optional title>
    str: The next label.

Receives: <optional title>
    int: The next index sent to the generator.

Raises:
    ValueError: If the input is empty.

Warns: <optional title>
    UserWarning: If the fallback is used.

Examples: <optional title>
    >>> len([1, 2])
    2

Functions:
    encode: Encode a value.

Methods: <optional title>
    decode: Decode a value.

Classes: <optional title>
    Encoder: Encode and decode values.

Type Aliases: <optional title>
    Index: A row identifier.

Modules: <optional title>
    codecs: Built-in codecs.
```

Section names are case-insensitive. `Args` also accepts `Arguments`, `Params`,
and `Parameters`. `Other Parameters` accepts `Keyword Args`, `Keyword Arguments`,
`Other Args`, `Other Arguments`, and `Other Params`. `Type Parameters` accepts
`Type Args`, `Type Arguments`, and `Type Params`. `Exceptions`, `Warnings`, and
`Methods` are aliases for `Raises`, `Warns`, and `Functions`, respectively.
The site's list layout uses the standard headings for `Raises` and module-level
`Functions`. Class-level `Methods` displays its custom title.

### Admonitions

Griffe turns other `Heading:` blocks into admonitions, including custom headings
such as `See Also:` and `Diagram:`. Use `Example:` for a callout with Markdown
content and `Examples:` for a section that recognizes bare `>>>` prompts.
`Warning:` is a callout. `Warns:` and `Warnings:` document warnings emitted by
the code. See [mkdocstrings' Google-style admonitions](https://mkdocstrings.github.io/python/usage/docstrings/google/#google-style-admonitions).

````text
Note: <optional title>
    Call `fit` before encoding.

Warning: <optional title>
    Fitting replaces the stored parameters.

Example: <optional title>
    ```pycon
    >>> 2 + 2
    4
    ```

See Also: <optional title>
    `Encoder`

References: <optional title>
    - [Zensical](https://zensical.org/docs/authoring/markdown/)

Assumptions: <optional title>
    Timestamps are sorted.

Todo: <optional title>
    Add a streaming example.

Diagram: <optional title>
    ```text
    Input ──▶ Encoder ──▶ Output
    ```
````

Use `!!! type` in Markdown pages. The theme styles the twelve types below.
Their docstring equivalents use the same styles, so `Tip:` uses the `tip` style.
Custom headings use the default style. Use `???` for a collapsible block and
`???+` to start it open. See the
[Zensical Markdown guide](https://zensical.org/docs/authoring/markdown/) and the
[Zensical admonition reference](https://zensical.org/docs/authoring/admonitions/).

```markdown
!!! note "<optional title>"
    Call `fit` first.

!!! abstract "<optional title>"
    The encoder rescales each column.

!!! info "<optional title>"
    Output preserves column order.

!!! tip "<optional title>"
    Fit on the training split.

!!! success "<optional title>"
    Decoding recovered the original values.

??? question "<optional title>"
    Missing values pass through unchanged.

!!! warning "<optional title>"
    Fitting replaces the stored parameters.

!!! failure "<optional title>"
    Fitting failed because the input was empty.

!!! danger "<optional title>"
    This operation overwrites the output file.

!!! bug "<optional title>"
    Empty columns can produce an invalid scale.

???+ example "<optional title>"
    Call `encoder.encode(data)` after fitting.

!!! quote "<optional title>"
    > The order of the columns matters.
```

The `text` fence in `Diagram:` preserves a plain-text diagram. Rendering a
diagram from a `mermaid` fence requires registering the Mermaid custom fence in
[`zensical.toml`](zensical.toml). See the [Zensical diagram configuration](https://zensical.org/docs/authoring/diagrams/#configuration).
