"""
The XG-7001 filter for the rates above 96 kHz, made from the 96 kHz one.

Nothing says where the 96 kHz numbers came from. Read as a filter, they are a first-order
bass boost: it turns over at 250 Hz, levels off at 2.5 Hz, and has gain 1 at the top
(+0.263 dB at 1 kHz). A filter for another rate is that same filter's own pole and zero, put
at that rate, with the same gain at the top.

    python3 carry_xg7001.py
"""
import numpy as np
from curves import digital, dB, frequency_from_point, analog_shelf, REGIONS, region_name
from filters import FILTERS


def shelf(pole_hz, zero_hz, gain_at_top, rate):
    """A first-order shelf as (b, a), by the bilinear transform."""
    k = rate / np.pi
    return ([gain_at_top * (k + zero_hz) / (k + pole_hz), -gain_at_top * (k - zero_hz) / (k + pole_hz)],
            [1.0, -(k - pole_hz) / (k + pole_hz)])


def carried(rate=192000.0):
    b, a = FILTERS[96000]["xg7001"]
    pole_hz = frequency_from_point(-a[1], 96000.0)
    zero_hz = frequency_from_point(-b[1] / b[0], 96000.0)
    gain_at_top = b[0] * (96000.0 / np.pi + pole_hz) / (96000.0 / np.pi + zero_hz)
    return pole_hz, zero_hz, gain_at_top, shelf(pole_hz, zero_hz, gain_at_top, rate)


if __name__ == "__main__":
    b96, a96 = FILTERS[96000]["xg7001"]
    pole_hz, zero_hz, gain_at_top, _ = carried()
    print(f"the 96 kHz filter: pole {pole_hz:.5f} Hz, zero {zero_hz:.5f} Hz, gain at the top {dB(gain_at_top):+.6f} dB,")
    print(f"  {dB(digital(b96, a96, 1000.0, 96000.0)):+.6f} dB at 1 kHz, {dB((b96[0] + b96[1]) / (1 + a96[1])):.3f} dB at 0 Hz")
    f = np.geomspace(20, 47990, 4000)
    live = dB(digital(b96, a96, f, 96000.0))
    exact = dB(analog_shelf(f, 2.5, 250.0)) - live
    for rate in sorted(r for r in FILTERS if r > 96000):
        b, a = carried(float(rate))[3]
        kept = FILTERS[rate]["xg7001"]
        print(f"\ncarried to {rate / 1000:g} kHz:  b =", [float("%.16g" % v) for v in b], " a =", [float("%.16g" % v) for v in a])
        print("  differs from filters.py's entry by at most",
              max(abs(p - q) for p, q in zip(list(b) + list(a), list(kept[0]) + list(kept[1]))))
        gap = dB(digital(b, a, f, float(rate))) - live
        print("  level against the 96 kHz filter, dB, worst point in each region:")
        print(f"  {'region':<20}{'this filter':>16}{'an exact 2.5 / 250 Hz shelf':>30}")
        for low, high in REGIONS[:9]:
            m = (f >= low) & (f <= high)
            print(f"  {region_name(low, high):<20}{gap[m][np.argmax(abs(gap[m]))]:>+16.6f}{exact[m][np.argmax(abs(exact[m]))]:>+30.6f}")
