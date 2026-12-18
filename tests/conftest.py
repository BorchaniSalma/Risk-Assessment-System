import os
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use('Agg')  # no display needed for the confusion-matrix plot

# The modules read config.json from the current directory at import time,
# so run the tests from the repository root.
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))


@pytest.fixture
def sample_csv(tmp_path):
    """200 real rows from practicedata, written to a temporary CSV."""
    import pandas as pd

    path = tmp_path / 'sample.csv'
    pd.read_csv(ROOT / 'practicedata' / 'train1.csv').head(200).to_csv(
        path, index=False)
    return path
