import pickle
from tempfile import TemporaryFile

import numpy as np
from array_api_compat import array_namespace


class HoldsNamespace:
    def __init__(self) -> None:
        self.xp = array_namespace(np.array([1, 2, 3]))


def test_pickle() -> None:
    obj = HoldsNamespace()

    with TemporaryFile() as f:
        pickle.dump(obj, f)
