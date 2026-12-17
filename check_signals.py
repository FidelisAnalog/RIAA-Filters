"""
Each filter and its inverse, run on signals with scipy.signal.lfilter in double precision,
to show that it is stable and does what its numbers say.

For each one:
  largest pole      how close its largest pole is to 1 (it must be under 1)
  impulse tail      the last second of a 30-second impulse response, against its peak
  tones             tones from 20 Hz up: the level that comes out, against the level the
                    numbers give; the largest gap, in dB
  there and back    60 s of noise through the filter and then its inverse, against the input
  5 minutes         5 minutes of 24-bit noise with an offset: finite, and how steady its
                    spread is from the second minute on
  40 digits         4 seconds of output against the same sum done with 40-digit numbers

The XG-7001 filter is two filters run one after the other, and is checked as that. It has no
inverse, so it has no "there and back".

    python3 check_signals.py            192 kHz
    python3 check_signals.py 176400     another rate in filters.py

It takes a few minutes and about 3 GB of memory.
"""
import sys
from decimal import Decimal, getcontext
import numpy as np
from scipy.signal import lfilter
from curves import digital, dB
from filters import FILTERS


def as_list(entry):
    """A filter as a list of (b, a) to be run one after the other: one for all but the XG-7001."""
    return entry if isinstance(entry, list) else [entry]


def both_ways(name, filters):
    """The filter, and its inverse when it is a single (b, a)."""
    filters = [(np.array(b, float), np.array(a, float)) for b, a in filters]
    yield name, filters
    if len(filters) == 1:
        b, a = filters[0]
        yield name + " inverse", [(a / b[0], b / b[0])]


def run(filters, x):
    for b, a in filters:
        x = lfilter(b, a, x, axis=0)
    return x


def tone_level(filters, f0, rate):
    n = int(rate * 3); t = np.arange(n) / rate
    y = run(filters, np.sin(2 * np.pi * f0 * t))
    last = slice(int(rate * 2), n)
    parts = np.column_stack([np.sin(2 * np.pi * f0 * t[last]), np.cos(2 * np.pi * f0 * t[last])])
    c, *_ = np.linalg.lstsq(parts, y[last], rcond=None)
    return 20 * np.log10(np.hypot(*c))


def with_40_digits(filters, x):
    getcontext().prec = 40
    x = [Decimal(repr(float(v))) for v in x]
    for b, a in filters:
        n = max(len(b), len(a), 3)          # 3 numbers in each list, or 5 for the longer 96 kHz treble filter
        b = [Decimal(repr(float(v))) for v in b] + [Decimal(0)] * (n - len(b))
        a = [Decimal(repr(float(v))) for v in a] + [Decimal(0)] * (n - len(a))
        y = []; xs = [Decimal(0)] * (n - 1); ys = [Decimal(0)] * (n - 1)     # the last inputs and outputs, newest first
        for xn in x:
            yn = (b[0] * xn + sum(bk * xk for bk, xk in zip(b[1:], xs)) - sum(ak * yk for ak, yk in zip(a[1:], ys))) / a[0]
            y.append(yn); xs = [xn] + xs[:-1]; ys = [yn] + ys[:-1]
        x = y
    return np.array([float(v) for v in x])


if __name__ == "__main__":
    rate = int(sys.argv[1]) if len(sys.argv) > 1 else 192000
    rng = np.random.default_rng(11)
    tones = [f for f in (20, 50, 100, 500, 1000, 2122, 10000, 20000, 30000, 40000, 50000, 70000, 90000) if f < rate / 2]
    noise = rng.standard_normal(rate * 60)
    long_run = (rng.integers(-2**23, 2**23, rate * 300, dtype=np.int32) // 4 + 2**20) * 256
    short = rng.standard_normal(rate * 4) + 0.5
    print(f"{rate / 1000:g} kHz")
    print(f"{'filter':<28}{'largest pole':>14}{'impulse tail':>14}{'tones':>14}{'there and back':>16}{'5 minutes':>22}{'40 digits':>12}")
    for name, entry in FILTERS[rate].items():
        for label, filters in both_ways(name, as_list(entry)):
            pole = max(np.abs(np.roots(a)).max() for b, a in filters)
            impulse = np.zeros(rate * 30); impulse[0] = 1.0
            h = run(filters, impulse); tail = np.abs(h[-rate:]).max() / np.abs(h).max()
            gap = max(abs(tone_level(filters, f0, rate) - sum(dB(digital(b, a, float(f0), rate)) for b, a in filters)) for f0 in tones)
            there_and_back = "no inverse"
            if len(filters) == 1:
                (b, a), = filters
                there_and_back = f"{np.abs(lfilter(a, b, lfilter(b, a, noise)) - noise).max() / noise.std():.1e}"
            y = run(filters, long_run)
            spread = [y[rate * 60 * k:rate * 60 * (k + 1)].std() for k in range(1, 5)]
            finite = np.isfinite(y).all(); del y
            exact = with_40_digits(filters, short)
            digits = np.abs(run(filters, short) - exact).max() / exact.std()
            print(f"{label:<28}{pole:>14.9f}{tail:>14.1e}{gap:>11.1e} dB{there_and_back:>16}"
                  f"{('finite, ' if finite else 'NOT FINITE, ') + '%.3f' % (max(spread) / min(spread)):>22}{digits:>12.1e}")

    # the sample types a WAV reader gives, mono and stereo
    b, a = FILTERS[rate]["riaa_bass"]
    x = rng.integers(-2**15, 2**15, (rate, 2))
    base = lfilter(b, a, x.astype(np.float64), axis=0)
    for kind in (np.int16, np.int32, np.float32):
        y = lfilter(b, a, x.astype(kind), axis=0)
        print(f"{np.dtype(kind).name} stereo in: {y.dtype} out, differs from a float64 run by at most {np.abs(y - base).max():.1e}")
