"""
Work a filter's numbers out by Wurcer's method (Linear Audio Volume 10, "Record replay RIAA
correction in the digital domain").

A filter here has two poles and two zeros on the real axis. A digital filter cannot copy an
analog curve exactly, so the four are searched for: the ones that make the largest gap between
the filter's level and the analog curve's level as small as it can be, over a chosen range of
frequencies. Outside that range the filter is not looked at.

Wurcer's own search, and the found 2025 scripts, use a grid and then a Nelder-Mead polish.
This one starts from many points, polishes each with Nelder-Mead, then solves it as "make the
largest gap smallest" outright, and keeps the best. The method has many answers that are
equally good inside the range; they differ outside it.

    python3 search.py            runs every search for 192 kHz and compares with filters.py
    python3 search.py 176400     the same for another rate (compared with filters.py if it has the rate)
"""
import sys
import numpy as np
from scipy.optimize import minimize
from curves import (analog_bass, analog_treble, analog_bass_doubled, dB, point_from_frequency,
                    digital, level_error, T1, T2, T3)


def search(rate, analog, starts, lowest=20.0, highest=20000.0, count=400):
    """
    In:  rate - the sample rate. analog - the curve to copy. starts - starting points, each
         [pole Hz, pole Hz, zero Hz, zero Hz]. lowest, highest, count - the frequencies looked at.
    Out: {"gap_db": the largest gap minus the smallest, over the range,
          "poles_hz", "zeros_hz", "b", "a"}. b and a are not scaled: b[0] and a[0] are 1.
    """
    f = np.geomspace(lowest, highest, count)
    target = dB(analog(f))
    w = np.exp(2j * np.pi * f / rate)

    def level(x):                       # x: the log of the four frequencies
        with np.errstate(all="ignore"):
            fr = np.exp(x[:4])
            p, z = point_from_frequency(fr[:2], rate), point_from_frequency(fr[2:], rate)
            return dB((w - z[0]) * (w - z[1]) / ((w - p[0]) * (w - p[1])))

    def gap(x):
        e = target - level(x)
        e = e.max() - e.min()
        return e if np.isfinite(e) else 1e10

    polish = {"maxiter": 40000, "maxfev": 40000, "xatol": 1e-13, "fatol": 1e-15}
    best = None
    for start in starts:
        x = minimize(gap, np.log(np.array(start, float)), method="Nelder-Mead", options=polish).x
        # "make the largest gap smallest", as a smooth problem: the smallest t with -t <= e - c <= t
        e = target - level(x)
        y0 = np.concatenate([x, [(e.max() + e.min()) / 2, (e.max() - e.min()) / 2]])
        limits = [{"type": "ineq", "fun": lambda y: y[5] - ((target - level(y)) - y[4])},
                  {"type": "ineq", "fun": lambda y: y[5] + ((target - level(y)) - y[4])}]
        with np.errstate(all="ignore"):
            solved = minimize(lambda y: y[5] * 1e3, y0, constraints=limits, method="SLSQP",
                              options={"maxiter": 2000, "ftol": 1e-16}).x[:4]
        for candidate in (x, solved):
            if best is None or gap(candidate) < best[0]:
                best = (gap(candidate), candidate.copy())
        again = minimize(gap, best[1], method="Nelder-Mead", options=polish).x
        if gap(again) < best[0]:
            best = (gap(again), again.copy())
    value, x = best
    fr = np.exp(x)
    return {"gap_db": float(value), "poles_hz": fr[:2].tolist(), "zeros_hz": fr[2:].tolist(),
            "b": np.poly(point_from_frequency(fr[2:], rate)).tolist(),
            "a": np.poly(point_from_frequency(fr[:2], rate)).tolist()}


def treble_starts(rate, known=(), scattered=60, seed=7):
    f3 = 1 / (2 * np.pi * T3)
    rng = np.random.default_rng(seed)
    k = rate / 96000.0
    starts = [list(s) for s in known] + [[f3, 46671 * k, 33578 * k, 59118 * k]]   # Wurcer's 96 kHz layout, moved to the rate
    for _ in range(scattered):
        starts.append([f3 * rng.uniform(.97, 1.03), rate * rng.uniform(.2, .9),
                       rate * rng.uniform(.15, .8), rate * rng.uniform(.3, 1.5)])
    return starts


def bass_starts(rate, pole_hz, zero_hz, scattered=40, seed=3):
    rng = np.random.default_rng(seed)
    starts = [[pole_hz, 70000 * rate / 96000.0, zero_hz, 70002 * rate / 96000.0]]
    for _ in range(scattered):
        extra = rate * rng.uniform(.2, 1.5)
        starts.append([pole_hz * rng.uniform(.98, 1.02), extra, zero_hz * rng.uniform(.98, 1.02), extra * rng.uniform(.98, 1.02)])
    return starts


def show(name, found):
    print(f"\n{name}: largest gap minus smallest over the range, {found['gap_db']:.9f} dB")
    print("  poles Hz", [round(v, 6) for v in found["poles_hz"]], " zeros Hz", [round(v, 6) for v in found["zeros_hz"]])
    print("  b", [float("%.14g" % v) for v in found["b"]])
    print("  a", [float("%.14g" % v) for v in found["a"]])


def against(name, found, kept, rate, analog, top):
    """How far the filter just found is from the one kept in filters.py, in level, up to `top` Hz."""
    f = np.geomspace(20.0, top, 4000)
    d = level_error(found["b"], found["a"], rate, analog, f) - level_error(*kept, rate, analog, f)
    print(f"  against filters.py's {name}: levels differ by at most {np.abs(d).max():.7f} dB from 20 Hz to {top / 1000:g} kHz")


if __name__ == "__main__":
    rate = float(sys.argv[1]) if len(sys.argv) > 1 else 192000.0
    f1, f2 = 1 / (2 * np.pi * T1), 1 / (2 * np.pi * T2)
    import filters
    known = []
    if int(rate) in filters.TREBLE_FOUND_AT_HZ:
        poles, zeros = filters.TREBLE_FOUND_AT_HZ[int(rate)]
        known = [poles + zeros]

    treble_50 = search(rate, analog_treble, treble_starts(rate, known), highest=min(50000.0, rate / 2 * 0.95), count=600)
    show("treble, fitted from 20 Hz to 50 kHz", treble_50)
    treble_20 = search(rate, analog_treble, treble_starts(rate, seed=1))
    show("treble, fitted from 20 Hz to 20 kHz (Wurcer's range)", treble_20)
    bass = search(rate, analog_bass, bass_starts(rate, f1, f2))
    show("bass, fitted from 20 Hz to 20 kHz", bass)
    doubled = search(rate, analog_bass_doubled, bass_starts(rate, 2 * f1, 2 * f2))
    show("bass with both turnover frequencies doubled (Ortofon), fitted from 20 Hz to 20 kHz", doubled)

    if int(rate) in filters.FILTERS:
        kept = filters.FILTERS[int(rate)]
        print()
        against("riaa_treble", treble_50, kept["riaa_treble"], rate, analog_treble, min(50000.0, rate / 2 * 0.95))
        against("riaa_bass", bass, kept["riaa_bass"], rate, analog_bass, rate / 2 * 0.999)
        against("ortofon_flokason", doubled, kept["ortofon_flokason"], rate, analog_bass_doubled, rate / 2 * 0.999)
