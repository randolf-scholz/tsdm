import pickle
from unittest.mock import patch

import numpy as np
import pytest
from array_api_compat import array_namespace


class HoldsNamespace:
    def __init__(self, arg) -> None:
        self.xp = array_namespace(arg, use_compat=True)


def test_pickle() -> None:
    obj = HoldsNamespace(np.ones(1))

    with pytest.raises(TypeError, match="cannot pickle"):
        pickle.dumps(obj)

    def pickle_fn(_protocol, /):
        return __import__, (obj.xp.__name__, None, None, ("",))

    # noinspection unresolved-references
    with patch.object(obj.xp, "__reduce_ex__", pickle_fn):
        restored = pickle.loads(pickle.dumps(obj))

    assert restored.xp is obj.xp
