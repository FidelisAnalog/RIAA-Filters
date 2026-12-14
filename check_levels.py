"""
How close each filter's level is to the analog curve it copies, by region, with where the
worst point is. Each level is taken against its own level at 1 kHz.

A plus means the filter is above the curve. An inverse (b and a swapped) is off by the same
amounts with the sign turned around.

    python3 check_levels.py
"""
import numpy as np
from curves import (analog_bass, analog_treble, analog_riaa, analog_bass_doubled, digital, dB,
                    level_error, worst_by_region, region_name, dense_frequencies)
from filters import FILTERS, OTHER_192K_TREBLE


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


if __name__ == "__main__":
    for rate, set_ in FILTERS.items():
        k = f"{rate // 1000} kHz"
        print("\n" + "=" * 78 + f"\n{k}\n" + "=" * 78)
        bt, at = set_["riaa_treble"]; bb, ab = set_["riaa_bass"]
        table(f"{k} treble filter alone, against the analog 75 us part", bt, at, rate, analog_treble)
        table(f"{k} bass filter alone, against the analog 3180 / 318 us part", bb, ab, rate, analog_bass)
        table(f"{k} treble and bass together, against the whole RIAA curve",
              np.polymul(bt, bb), np.polymul(at, ab), rate, analog_riaa)
        table(f"{k} Ortofon filter, against the bass part with both turnovers doubled",
              *set_["ortofon_flokason"], rate, analog_bass_doubled)

    print("\n" + "=" * 78 + "\nWhere each treble filter leaves the analog curve\n" + "=" * 78)
    crossings("96 kHz (Wurcer's published design)", *FILTERS[96000]["riaa_treble"], 96000, analog_treble)
    crossings("192 kHz, chosen (fitted to 50 kHz)", *FILTERS[192000]["riaa_treble"], 192000, analog_treble)
    for name, (b, a) in OTHER_192K_TREBLE.items():
        crossings(f"192 kHz, {name}", b, a, 192000, analog_treble)

    print("\n" + "=" * 78 + "\n192 kHz treble filters side by side: level error in dB\n" + "=" * 78)
    columns = {"chosen": FILTERS[192000]["riaa_treble"], **OTHER_192K_TREBLE}
    print(f"{'Hz':>8}" + "".join(f"{name:>26}" for name in columns))
    for q in (20, 1000, 10000, 20000, 25000, 30000, 35000, 40000, 45000, 48000, 50000, 60000, 70000, 80000, 90000, 95900):
        print(f"{q:>8}" + "".join(f"{level_error(b, a, 192000, analog_treble, np.array([float(q)]))[0]:>+26.5f}" for b, a in columns.values()))
