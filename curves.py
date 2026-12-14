"""
The analog curves the filters are meant to copy, and a digital filter's response.

Everything else here imports this file. It needs numpy only.
"""
import numpy as np

# The three RIAA time constants, in seconds.
T1, T2, T3 = 3180e-6, 318e-6, 75e-6


# ---- the analog curves, as a complex response at frequency f (Hz), for playback ----

def analog_bass(f):
    """The bass part of the RIAA curve: 3180 and 318 microseconds (50.05 and 500.5 Hz)."""
    s = 2j * np.pi * np.asarray(f, float)
    return (1 + s * T2) / (1 + s * T1)


def analog_treble(f):
    """The treble part of the RIAA curve: 75 microseconds (2122 Hz)."""
    s = 2j * np.pi * np.asarray(f, float)
    return 1 / (1 + s * T3)


def analog_riaa(f):
    """The whole RIAA playback curve."""
    return analog_bass(f) * analog_treble(f)


def analog_bass_doubled(f):
    """The bass part with both turnover frequencies doubled (100.1 Hz and 1001 Hz)."""
    s = 2j * np.pi * np.asarray(f, float)
    return (1 + s * T2 / 2) / (1 + s * T1 / 2)


def analog_shelf(f, pole_hz, zero_hz):
    """A first-order shelf with gain 1 at the top."""
    s = 2j * np.pi * np.asarray(f, float)
    return (s + 2 * np.pi * zero_hz) / (s + 2 * np.pi * pole_hz)


# ---- a digital filter ----

def digital(b, a, f, rate):
    """The response of the filter y = lfilter(b, a, x) at frequency f, at a sample rate."""
    z1 = np.exp(-2j * np.pi * np.asarray(f, float) / rate)      # z to the minus one
    return sum(bk * z1 ** k for k, bk in enumerate(b)) / sum(ak * z1 ** k for k, ak in enumerate(a))


def dB(x):
    return 20 * np.log10(np.abs(x))


def point_from_frequency(f, rate):
    """Wurcer's map from a frequency to a point on the real axis of the z plane."""
    return (rate / np.pi - f) / (rate / np.pi + f)


def frequency_from_point(z, rate):
    return (rate / np.pi) * (1 - z) / (1 + z)


def scaled_to_0db_at_1khz(b, a, rate):
    """The same filter with its level moved so that it reads 0 dB at 1 kHz."""
    gain = abs(digital(b, a, 1000.0, rate))
    return [float(v / gain) for v in b], [float(v) for v in a]


# ---- level error against an analog curve ----

def level_error(b, a, rate, analog, f):
    """Digital minus analog, in dB, each taken against its own level at 1 kHz."""
    d = dB(digital(b, a, f, rate)) - dB(digital(b, a, 1000.0, rate))
    t = dB(analog(f)) - dB(analog(1000.0))
    return d - t


REGIONS = [(20, 50), (50, 200), (200, 1000), (1000, 5000), (5000, 10000), (10000, 20000),
           (20000, 30000), (30000, 40000), (40000, 48000), (48000, 50000), (50000, 70000),
           (70000, 90000), (90000, 96000)]


def region_name(low, high):
    def one(x):
        return f"{x / 1000:g} kHz" if x >= 1000 else f"{x:g} Hz"
    return f"{one(low)} to {one(high)}"


def dense_frequencies(rate, lowest=20.0, count=40000):
    """Log-spaced frequencies from the lowest up to just under half the sample rate."""
    return np.geomspace(lowest, rate / 2 * 0.99999, count)


def worst_by_region(f, error, rate):
    """For each region: (low, high, lowest error, highest error, the worst error, where it is)."""
    rows = []
    for low, high in REGIONS:
        inside = (f >= low) & (f <= high) & (f < rate / 2)
        if not inside.any():
            continue
        e, ff = error[inside], f[inside]
        k = np.argmax(np.abs(e))
        rows.append((low, high, e.min(), e.max(), e[k], ff[k]))
    return rows
