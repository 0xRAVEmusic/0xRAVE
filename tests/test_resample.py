"""Çok çekirdekli resample_poly'nin scipy ile bit bit aynı sonucu verdiğini doğrular."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly as scipy_resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.audio.dsp.resample import MIN_PARALLEL_SAMPLES, resample_poly


@pytest.mark.parametrize("up,down", [(4, 1), (1, 4), (147, 160)])
@pytest.mark.parametrize("n", [1000, MIN_PARALLEL_SAMPLES, MIN_PARALLEL_SAMPLES + 1, 500_003])
def test_matches_scipy_bit_for_bit(up, down, n):
    stereo = np.random.default_rng(2002).standard_normal((n, 2))
    for sig in (stereo, stereo[:, 0], stereo.astype(np.float32)):
        expected = scipy_resample_poly(sig, up, down, axis=0)
        actual = resample_poly(sig, up, down, axis=0)
        assert actual.dtype == expected.dtype
        assert np.array_equal(actual, expected)
