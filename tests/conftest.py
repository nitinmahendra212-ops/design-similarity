from pathlib import Path

import pytest

from designsim.synthetic import make_synthetic_c2s


@pytest.fixture(scope="session")
def c2s_root(tmp_path_factory) -> Path:
    return make_synthetic_c2s(tmp_path_factory.mktemp("c2s"), n_items=10, consumers_per_item=2, seed=0)
