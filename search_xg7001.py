"""
Work out the XG-7001 filter: the record's own bass boost from 20 Hz up, with the turntable
rumble below 20 Hz taken out.

The boost is the first-order filter kept in filters.py as XG7001_FIRST_ORDER_96K. By itself
it goes on rising below the record's 20 Hz start, all the way down to 2.5 Hz, so it raises the
rumble with it: 5 Hz comes out 11 dB higher than 20 Hz.

The method is search.py's (Wurcer's): the poles and zeros are searched for, to make the
largest gap between the filter's level and the boost's level as small as it can be, from 20 Hz
to 47.6 kHz (50 kHz at the higher rates). One requirement is added: from 4.5 to 9.5 Hz, where
the rumble is, the filter must be at least 25 dB below the boost.

The filter has four poles and four zeros. The poles are two pairs, free to leave the real axis.
One zero is at 0 Hz, so that an offset in the recording is taken out; one is free on the real
axis; the other two are a pair at one frequency, where the filter lets nothing through.

It is two filters of three numbers in each list, run one after the other. They are not
multiplied out into one: the poles are so close to 1 that a single pair of lists cannot hold
them in double precision.

    python3 search_xg7001.py           every rate in filters.py, each compared with its entry there
    python3 search_xg7001.py 96000     one rate

It takes about 10 seconds for each rate.
"""
import sys
import warnings
import numpy as np
from scipy.optimize import minimize
from curves import digital, dB, frequency_from_point, point_from_frequency
from filters import FILTERS, XG7001_FIRST_ORDER_96K

RUMBLE = (4.5, 9.5)         # Hz
RUMBLE_DOWN_DB = 25.0


def first_order(rate):
    """The bass boost at a rate, as (b, a): the 96 kHz one's own pole, zero and gain at the top, put at that rate."""
    b, a = XG7001_FIRST_ORDER_96K
    if rate == 96000:
        return b, a
    pole_hz, zero_hz = frequency_from_point(-a[1], 96000.0), frequency_from_point(-b[1] / b[0], 96000.0)
    gain_at_top = b[0] * (96000.0 / np.pi + pole_hz) / (96000.0 / np.pi + zero_hz)
    k = rate / np.pi
    return ([gain_at_top * (k + zero_hz) / (k + pole_hz), -gain_at_top * (k - zero_hz) / (k + pole_hz)],
            [1.0, -(k - pole_hz) / (k + pole_hz)])


def points(x, rate):
    """
    The zeros and poles in the z plane. x holds logs: two pairs of poles, each a frequency in
    Hz and a sharpness (Q), then the free zero and the frequency of the pair of zeros, in Hz.
    """
    poles = []
    for log_hz, log_q in (x[0:2], x[2:4]):
        hz, q = np.exp(log_hz), np.exp(log_q)
        half = np.sqrt(complex(1 / (4 * q * q) - 1))
        poles += [hz * (1 / (2 * q) - half), hz * (1 / (2 * q) + half)]
    zero, pair = np.exp(x[4]), 1j * np.exp(x[5])
    return (point_from_frequency(np.array([zero, 0.0, -pair, pair]), rate),
            point_from_frequency(np.array(poles), rate))


def search(rate, starts=14, seed=1):
    """
    Out: {"gap_db": the largest gap from the boost, either way, over the range,
          "x": as points() takes it, "filters": [(b, a), (b, a)]}
    """
    top = min(50000.0, rate / 2 * 0.99167)
    f = np.unique(np.concatenate([np.linspace(20, 32, 90), np.geomspace(20, 600, 220), np.geomspace(600, top, 60)]))
    low = np.linspace(*RUMBLE, 60)
    boost = first_order(rate)
    target, target_low = dB(digital(*boost, f, rate)), dB(digital(*boost, low, rate))
    w, w_low = np.exp(2j * np.pi * f / rate), np.exp(2j * np.pi * low / rate)

    def level(x, w):
        zeros, poles = points(x, rate)
        return dB(np.prod(w[:, None] - zeros, axis=1) / np.prod(w[:, None] - poles, axis=1) + 1e-300)

    # x, then the filter's gain c in dB, then the gap t: the smallest t with -t <= error - c <= t
    limits = [{"type": "ineq", "fun": lambda y: y[7] - (level(y[:6], w) - target - y[6])},
              {"type": "ineq", "fun": lambda y: y[7] + (level(y[:6], w) - target - y[6])},
              {"type": "ineq", "fun": lambda y: (target_low + y[6] - level(y[:6], w_low) - RUMBLE_DOWN_DB) / 10}]
    bounds = [(np.log(2), np.log(40)), (np.log(.2), np.log(20))] * 2 + [(np.log(150), np.log(400)), (np.log(2), np.log(16)), (-200, 200), (0, 50)]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        x = np.log([rng.uniform(4, 19), rng.uniform(.4, 2.5), rng.uniform(4, 19), rng.uniform(.4, 2.5), 250.0, rng.uniform(4, 10)])
        e = level(x, w) - target
        y = np.concatenate([x, [(e.max() + e.min()) / 2, (e.max() - e.min()) / 2]])
        for weight in (1, 100, 100, 100):
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                again = minimize(lambda y: y[7] * weight, y, constraints=limits, bounds=bounds, method="SLSQP",
                                 options={"maxiter": 600, "ftol": 1e-13}).x
            if not np.all(np.isfinite(again)):
                break
            y = again
        e = level(y[:6], w) - target
        gap, gain = (e.max() - e.min()) / 2, (e.max() + e.min()) / 2
        if (target_low + gain - level(y[:6], w_low)).min() < RUMBLE_DOWN_DB - 0.01:
            continue
        if best is None or gap < best[0]:
            best = (gap, y[:6].copy(), gain)
    gap, x, gain = best
    if x[0] < x[2]:                      # the pair of poles with the higher frequency first
        x = x[[2, 3, 0, 1, 4, 5]]
    zeros, poles = points(x, rate)
    # the wider pair of poles goes with the two zeros on the real axis, the sharper one with the pair of zeros
    wide, sharp = (poles[:2], poles[2:]) if x[1] < x[3] else (poles[2:], poles[:2])
    first = (np.real(np.poly(zeros[:2])) * 10 ** (-gain / 20), np.real(np.poly(wide)))
    second = (np.real(np.poly(zeros[2:])), np.real(np.poly(sharp)))
    return {"gap_db": float(gap), "x": x, "filters": [([float(v) for v in b], [float(v) for v in a]) for b, a in (first, second)]}


def chain(filters, f, rate):
    """The level of filters run one after the other, in dB."""
    return sum(dB(digital(b, a, f, rate)) for b, a in filters)


if __name__ == "__main__":
    for rate in [int(v) for v in sys.argv[1:]] or sorted(FILTERS):
        found = search(rate)
        hz = np.exp(found["x"])
        print(f"\n{rate / 1000:g} kHz: the largest gap from the boost, 20 Hz to {min(50000.0, rate / 2 * 0.99167) / 1000:.1f} kHz, is {found['gap_db']:.6f} dB")
        print(f"  poles: a pair at {hz[0]:.5f} Hz, Q {hz[1]:.5f}; a pair at {hz[2]:.5f} Hz, Q {hz[3]:.5f}")
        print(f"  zeros: 0 Hz; {hz[4]:.5f} Hz; a pair at {hz[5]:.5f} Hz")
        for b, a in found["filters"]:
            print("  b", [float("%.16g" % v) for v in b])
            print("  a", [float("%.16g" % v) for v in a])
        f = np.geomspace(4.0, rate / 2 * 0.999, 8000)
        apart = np.abs(chain(found["filters"], f, rate) - chain(FILTERS[rate]["xg7001"], f, rate))
        away = np.abs(f - hz[5]) > 0.1
        print(f"  against filters.py's xg7001: levels differ by at most {apart[f >= 20].max():.7f} dB from 20 Hz up,"
              f" and {apart[(f < 20) & away].max():.5f} dB from 4 to 20 Hz (leaving out 0.1 Hz each side of the pair of zeros)")
