"""
Çok çekirdekli `resample_poly`: scipy ile bit bit aynı sonucu verir, uzun sinyalde daha hızlıdır.

FIR filtrede her çıkış örneği yalnız yakınındaki giriş örneklerine bağlıdır. Bu yüzden sinyal, kenarlarında
filtre boyu kadar pay bırakılarak parçalara bölünüp ayrı iş parçacıklarında hesaplanabilir; scipy bu
hesap sırasında GIL'i bırakır. Kısa sinyaller doğrudan scipy'ye gider (iş parçacığı masrafı kazancı aşar).
"""
import os
from concurrent.futures import ThreadPoolExecutor
from math import gcd

import numpy as np
from scipy.signal import resample_poly as _scipy_resample_poly

MIN_PARALLEL_SAMPLES = 1 << 18
_WORKERS = max(1, min(8, (os.cpu_count() or 2) // 2))
_POOL = ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="resample")


def resample_poly(x: np.ndarray, up: int, down: int, axis: int = 0) -> np.ndarray:
    x = np.asarray(x)
    g = gcd(int(up), int(down))
    up, down = int(up) // g, int(down) // g
    n = x.shape[0]
    if axis != 0 or x.ndim > 2 or _WORKERS == 1 or n < MIN_PARALLEL_SAMPLES or up == down:
        return _scipy_resample_poly(x, up, down, axis=axis)

    # Parça sınırları `down` katı olmalı ki çıkış örnekleri tam sayı indekse denk gelsin.
    n_out = -(-n * up // down)
    half_len = 10 * max(up, down)
    pad = down * (half_len // (up * down) + 2)
    chunk = max(pad, -(-n // (_WORKERS * down)) * down)
    channels = [x] if x.ndim == 1 else [x[:, c] for c in range(x.shape[1])]
    out = np.empty((n_out,) + x.shape[1:], dtype=np.result_type(x.dtype, np.float32))

    def _run(channel: int, start: int) -> None:
        stop = min(n, start + chunk)
        lo = max(0, start - pad)
        part = _scipy_resample_poly(np.ascontiguousarray(channels[channel][lo:min(n, stop + pad)]), up, down)
        o0 = start * up // down
        o1 = n_out if stop == n else stop * up // down
        skip = (start - lo) * up // down
        target = out if x.ndim == 1 else out[:, channel]
        target[o0:o1] = part[skip:skip + (o1 - o0)]

    jobs = [_POOL.submit(_run, c, s) for c in range(len(channels)) for s in range(0, n, chunk)]
    for job in jobs:
        job.result()
    return out
