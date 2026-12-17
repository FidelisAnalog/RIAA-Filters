"""
How close each filter's level is to the analog curve it copies, by region, with where the
worst point is. Each level is taken against its own level at 1 kHz.

A plus means the filter is above the curve. An inverse (b and a swapped) is off by the same
amounts with the sign turned around.

The XG-7001 filter is compared with the record's bass boost (search_xg7001.py's first_order),
each at its own level, and its levels below 20 Hz are shown beside the boost's.

    python3 check_levels.py
"""
import numpy as np
from curves import (analog_bass, analog_treble, analog_riaa, analog_bass_doubled, digital, dB,
                    level_error, worst_by_region, region_name, dense_frequencies)
from filters import FILTERS, OTHER_192K_TREBLE
from search_xg7001 import first_order, chain


def table(title, b, a, rate, analog):
    f = dense_frequencies(rate)
    error = level_error(b, a, rate, analog, f)
    print(f"\n{title}   [{dB(digital(b, a, 1000.0, rate)):+.6f} dB at 1 kHz]")
    print(f"  {'region':<20}{'lowest':>11}{'highest':>11}{'worst':>11}   at")
    for low, high, lowest, highest, worst, where in worst_by_region(f, error, rate):
        print(f"  {region_name(low, high):<20}{lowest:>+11.5f}{highest:>+11.5f}{worst:>+11.5f}   {where:,.0f} Hz")


def crossings(name, b, a, rate, analog):
    f = np.arange(1000.0, rate / 2, 10.0)
    off = np.abs(level_error(b, a, rate, analog, f))
    passes = {limit: (f"{f[np.argmax(off > limit)]:,.0f} Hz" if (off > limit).any() else "never") for limit in (0.01, 0.05, 0.1)}
    print(f"  {name}: off by more than 0.01 dB from {passes[0.01]}, 0.05 dB from {passes[0.05]}, 0.1 dB from {passes[0.1]}")


def xg7001(title, filters, rate):
    f = dense_frequencies(rate)
    boost = first_order(rate)
    error = chain(filters, f, rate) - dB(digital(*boost, f, rate))
    print(f"\n{title}   [{chain(filters, 1000.0, rate):+.6f} dB at 1 kHz]")
    print(f"  {'region':<20}{'lowest':>11}{'highest':>11}{'worst':>11}   at")
    for low, high, lowest, highest, worst, where in worst_by_region(f, error, rate):
        print(f"  {region_name(low, high):<20}{lowest:>+11.5f}{highest:>+11.5f}{worst:>+11.5f}   {where:,.0f} Hz")
    print(f"  {'below 20 Hz':<20}{'boost':>11}{'filter':>11}{'difference':>11}")
    for q in (3.0, 4.5, 5.0, 7.0, 9.0, 9.5, 12.0, 15.0, 18.0, 20.0):
        was, now = dB(digital(*boost, q, rate)), chain(filters, q, rate)
        print(f"  {f'{q:g} Hz':<20}{was:>+11.3f}{now:>+11.3f}{now - was:>+11.3f}")


if __name__ == "__main__":
    for rate, set_ in FILTERS.items():
        k = f"{rate / 1000:g} kHz"
        print("\n" + "=" * 78 + f"\n{k}\n" + "=" * 78)
        bt, at = set_["riaa_treble"]; bb, ab = set_["riaa_bass"]
        table(f"{k} treble filter alone, against the analog 75 us part", bt, at, rate, analog_treble)
        table(f"{k} bass filter alone, against the analog 3180 / 318 us part", bb, ab, rate, analog_bass)
        table(f"{k} treble and bass together, against the whole RIAA curve",
              np.polymul(bt, bb), np.polymul(at, ab), rate, analog_riaa)
        table(f"{k} Ortofon filter, against the bass part with both turnovers doubled",
              *set_["ortofon_flokason"], rate, analog_bass_doubled)
        xg7001(f"{k} XG-7001 filter, against the record's bass boost", set_["xg7001"], rate)

    print("\n" + "=" * 78 + "\nWhere each treble filter leaves the analog curve\n" + "=" * 78)
    for rate, set_ in FILTERS.items():
        crossings(f"{rate / 1000:g} kHz, in use", *set_["riaa_treble"], rate, analog_treble)
    for name, (b, a) in OTHER_192K_TREBLE.items():
        crossings(f"192 kHz, {name}", b, a, 192000, analog_treble)

    print("\n" + "=" * 78 + "\n192 kHz treble filters side by side: level error in dB\n" + "=" * 78)
    columns = {"in use": FILTERS[192000]["riaa_treble"], **OTHER_192K_TREBLE}
    print(f"{'Hz':>8}" + "".join(f"{name:>26}" for name in columns))
    for q in (20, 1000, 10000, 20000, 25000, 30000, 35000, 40000, 45000, 48000, 50000, 60000, 70000, 80000, 90000, 95900):
        print(f"{q:>8}" + "".join(f"{level_error(b, a, 192000, analog_treble, np.array([float(q)]))[0]:>+26.5f}" for b, a in columns.values()))
