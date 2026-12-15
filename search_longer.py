"""
Work out a longer treble filter: four poles and four zeros on the real axis, where the
filters search.py finds have two and two. It is still one pair of lists, (b, a), with five
numbers in each.

Why: at 96 kHz a two-and-two treble filter cannot follow the 75 microsecond curve all the way
to the top of what a 96 kHz file is plotted to (47.6 kHz). Fitted from 20 Hz to 20 kHz it
drifts above that, to 1 dB at 48 kHz. Fitted from 20 Hz to 47.6 kHz it is 0.09 dB off, below
20 kHz too. With four and four it stays within 0.003 dB over that whole range.

The method is search.py's (Wurcer's, with more poles and zeros): the frequencies of the poles
and zeros are searched for, to make the largest gap between the filter's level and the analog
curve's level as small as it can be over the chosen range. It starts from many points, solves
each as "make the largest gap smallest", and polishes the best with Nelder-Mead. Every pole
and zero stays on the real axis inside the unit circle, so the filter and its inverse are
both stable.

    python3 search_longer.py     96 kHz, fitted from 20 Hz to 47.6 kHz, compared with filters.py

It takes about a minute.
"""
import numpy as np
from scipy.optimize import minimize
from curves import analog_treble, dB, point_from_frequency, level_error, scaled_to_0db_at_1khz, T3
from search import search, show, against
import filters


def search_longer(rate, analog, starts, lowest=20.0, highest=20000.0, count=600, top_count=500):
    """
    In:  rate - the sample rate. analog - the curve to copy. starts - starting points, each
         [pole Hz, ..., zero Hz, ...] with as many poles as zeros. lowest, highest - the range
         looked at. count - how many frequencies, log-spaced. top_count - how many more, spread
         evenly from 10 kHz to the top of the range, where the filter's level changes fastest.
    Out: the same as search.search gives.
    """
    f = np.unique(np.concatenate([np.geomspace(lowest, highest, count),
                                  np.linspace(min(10000.0, highest / 2), highest, top_count)]))
    target = dB(analog(f))
    w = np.exp(2j * np.pi * f / rate)
    n = len(starts[0]) // 2

    def level(x):                       # x: the log of the frequencies, poles first
        with np.errstate(all="ignore"):
            fr = np.exp(x[:2 * n])
            p, z = point_from_frequency(fr[:n], rate), point_from_frequency(fr[n:], rate)
            return dB(np.prod(w[:, None] - z[None, :], axis=1) / np.prod(w[:, None] - p[None, :], axis=1))

    def gap(x):
        e = target - level(x)
        e = e.max() - e.min()
        return e if np.isfinite(e) else 1e10

    def solved(x):
        # "make the largest gap smallest", as a smooth problem: the smallest t with -t <= e - c <= t
        e = target - level(x)
        y0 = np.concatenate([x, [(e.max() + e.min()) / 2, (e.max() - e.min()) / 2]])
        limits = [{"type": "ineq", "fun": lambda y: y[-1] - ((target - level(y)) - y[-2])},
                  {"type": "ineq", "fun": lambda y: y[-1] + ((target - level(y)) - y[-2])}]
        with np.errstate(all="ignore"):
            return minimize(lambda y: y[-1] * 1e3, y0, constraints=limits, method="SLSQP",
                            options={"maxiter": 3000, "ftol": 1e-16}).x[:2 * n]

    best = None
    for start in starts:
        x = np.log(np.array(start, float))
        for _ in range(3):
            again = solved(x)
            if not (np.all(np.isfinite(again)) and gap(again) < gap(x)):
                break
            x = again
        if best is None or gap(x) < best[0]:
            best = (gap(x), x.copy())
    polished = minimize(gap, best[1], method="Nelder-Mead",
                        options={"maxiter": 60000, "maxfev": 60000, "xatol": 1e-13, "fatol": 1e-15}).x
    if gap(polished) < best[0]:
        best = (gap(polished), polished.copy())
    value, x = best
    fr = np.exp(x)
    return {"gap_db": float(value), "poles_hz": fr[:n].tolist(), "zeros_hz": fr[n:].tolist(),
            "b": np.poly(point_from_frequency(fr[n:], rate)).tolist(),
            "a": np.poly(point_from_frequency(fr[:n], rate)).tolist()}


def longer_treble_starts(rate, known=(), count=4, scattered=150, seed=5):
    """One pole near the 75 microsecond turnover; the other poles and the zeros anywhere above."""
    f3 = 1 / (2 * np.pi * T3)
    rng = np.random.default_rng(seed)
    starts = [list(s) for s in known]
    for _ in range(scattered):
        starts.append([f3 * rng.uniform(.97, 1.03)]
                      + (rate * np.exp(rng.uniform(np.log(.15), np.log(4), count - 1))).tolist()
                      + (rate * np.exp(rng.uniform(np.log(.15), np.log(4), count))).tolist())
    return starts


def by_region(rate, columns, regions):
    """The worst point in each region, for each filter in columns: {name: (b, a)}."""
    print(f"\n  {'region':<22}" + "".join(f"{name:>36}" for name in columns))
    for low, high in regions:
        f = np.geomspace(low, min(high, rate / 2 * 0.99999), 20000)
        cells = []
        for b, a in columns.values():
            e = level_error(b, a, rate, analog_treble, f)
            k = np.argmax(np.abs(e))
            cells.append(f"{e[k]:+.5f} dB at {f[k]:,.0f} Hz")
        name = f"{low / 1000:g} to {high / 1000:g} kHz" if low >= 1000 else f"{low:g} Hz to {high / 1000:g} kHz"
        print(f"  {name:<22}" + "".join(f"{c:>36}" for c in cells))


if __name__ == "__main__":
    rate, top = 96000.0, 47600.0
    poles, zeros = filters.TREBLE_LONGER_FOUND_AT_HZ[int(rate)]

    longer = search_longer(rate, analog_treble, longer_treble_starts(rate, [poles + zeros]), highest=top)
    show("treble, four poles and four zeros, fitted from 20 Hz to 47.6 kHz", longer)
    against("riaa_treble", longer, filters.FILTERS[int(rate)]["riaa_treble"], rate, analog_treble, top)

    # two poles and two zeros over the same range, from the best point search.py finds for it
    shorter = search(rate, analog_treble, [[2156.4800318945286, 139091.18384208024, 39805.289310010085, 166994.78194425444]],
                     highest=top, count=600)
    show("treble, two poles and two zeros, fitted from 20 Hz to 47.6 kHz (not used)", shorter)

    print("\nLevel against the analog 75 us part, each taken against its own level at 1 kHz: the worst point in each region")
    by_region(rate,
              {"four and four, in use": filters.FILTERS[int(rate)]["riaa_treble"],
               "two and two, same range": scaled_to_0db_at_1khz(shorter["b"], shorter["a"], rate),
               "20 kHz fit (Wurcer's published)": filters.TREBLE_96K_20KHZ_FIT},
              [(20, 20000), (20000, 30000), (30000, 40000), (40000, 47600), (47600, 48000)])
