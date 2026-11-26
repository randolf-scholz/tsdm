def is_dunder(name: str, /) -> bool:
    r"""Check whether a valid identifier has exactly two boundary underscores.

    The name must contain at least one character between the leading and trailing
    underscore pairs. Names with three leading or trailing underscores are excluded.
    """
    return (
        name.isidentifier()
        and name.startswith("__")
        and not name.startswith("___")
        and name.endswith("__")
        and not name.endswith("___")
        and len(name) > 4
    )
