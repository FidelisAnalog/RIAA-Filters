# RIAA-Filters

Digital filters that copy the RIAA playback curve, for 96, 176.4 and 192 kHz audio: one for the
bass part of the curve, one for the treble part, and two record filters built the same way.
Here are the numbers, the scripts that worked them out, and the checks that show how close
they are.

Each filter is a pair of lists, `(b, a)`, for `scipy.signal.lfilter(b, a, x)`. Swapping `b`
and `a` gives the filter's inverse.

## The filters

They are in [`filters.py`](filters.py).

| Filter | What it copies | 96 kHz | 176.4 kHz | 192 kHz |
|---|---|---|---|---|
| `riaa_treble` | The treble part of the curve: 75 microseconds (2122 Hz) | `search_longer.py` | `search.py` | `search.py` |
| `riaa_bass` | The bass part: 3180 and 318 microseconds (50.05 and 500.5 Hz) | Wurcer's published design | `search.py` | `found/riaa_192k_optimizer.py`, 2025 |
| `ortofon_flokason` | The bass part with both turnover frequencies doubled (100.1 Hz and 1001 Hz) | `found/double_lf_biquad_optimizer.py` | `search.py` | `found/double_lf_biquad_optimizer.py` |
| `xg7001` | A bass boost that turns over at 250 Hz and levels off at 2.5 Hz | Not known where the numbers came from | `carry_xg7001.py`, from the 96 kHz one | `carry_xg7001.py`, from the 96 kHz one |

The `search.py` and `search_longer.py` ones were worked out on 2026-12-14.

Each reads 0 dB at 1 kHz, except `xg7001`, which reads +0.263 dB at 1 kHz and 0 dB at the top.

The bass and the treble filter are each right by themselves, so either can be used alone, as
its inverse, or both together.

## How the numbers are worked out

The method is Scott Wurcer's, from "Record replay RIAA correction in the digital domain",
Linear Audio Volume 10 (2015).

A digital filter cannot copy an analog curve exactly. So the filter's numbers are searched
for: the ones that keep the filter's level closest to the analog curve over a chosen range of
frequencies. This is what "fitted from 20 Hz to 20 kHz" means below. Outside the range the
filter is not looked at, and it ends up wherever it ends up.

Wurcer fitted from 20 Hz to 20 kHz. That leaves the treble filter free to drift above 20 kHz.
The 176.4 and 192 kHz treble filters here were fitted from 20 Hz to 50 kHz, so that they hold
across all of a test record that sweeps to 50 kHz.

At 96 kHz a treble filter of that size, two poles and two zeros, cannot hold to the top of
what a 96 kHz file is plotted to (47.6 kHz). Wurcer's published one, fitted from 20 Hz to
20 kHz, is 0.19 dB off at 40 kHz and 1 dB off at 48 kHz. One fitted from 20 Hz to 47.6 kHz is
0.09 dB off, below 20 kHz too. So the 96 kHz treble filter here is longer: four poles and
four zeros, five numbers in each list, fitted from 20 Hz to 47.6 kHz by `search_longer.py`.
The 20 kHz fit, Wurcer's published 96 kHz treble filter, is kept in `filters.py` as
`TREBLE_96K_20KHZ_FIT`.

The method has many answers that are equally good inside the range. They differ outside it.
That is why the found scripts each give a different 192 kHz treble filter (see "What the
found scripts give").

## How close they are

Level against the analog curve, in dB, each taken against its own level at 1 kHz. The worst
point in each region. A plus means the filter is above the curve. An inverse is off by the
same amount the other way.

**Treble** (the same figures hold for treble and bass together, because the bass adds nothing):

| Region | 96 kHz | 176.4 kHz | 192 kHz |
|---|---|---|---|
| 20 Hz to 20 kHz | +0.0028 at 4.7 kHz | 0.00013 | 0.00006 |
| 20 to 30 kHz | +0.0028 at 29.4 kHz | 0.00005 | 0.00003 |
| 30 to 40 kHz | +0.0028 at 30 kHz | 0.00013 | 0.00006 |
| 40 to 48 kHz | +0.043 at 48 kHz (0.0028 up to 47.6 kHz) | 0.00010 | 0.00005 |
| 48 to 50 kHz | | 0.00013 | 0.00006 |
| 50 to 70 kHz | | +0.079 at 70 kHz | +0.034 at 70 kHz |
| 70 to 88.2 kHz | | +0.97 at 88.2 kHz | +0.46 at 88.2 kHz |
| 88.2 to 96 kHz | | | +1.0 at 96 kHz |

Where each treble filter is more than a given amount off:

| | 0.01 dB from | 0.05 dB from | 0.1 dB from |
|---|---|---|---|
| 96 kHz | 47.7 kHz | never | never |
| 176.4 kHz | 60.3 kHz | 67.5 kHz | 71.3 kHz |
| 192 kHz | 63.8 kHz | 72.2 kHz | 76.5 kHz |

**Bass:** within 0.00014 dB from 20 Hz to 48 kHz at 96 kHz, within 0.00005 dB up to 88.2 kHz
at 176.4 kHz, and within 0.00003 dB up to 96 kHz at 192 kHz.

**Ortofon:** within 0.0004 dB at 96 kHz and within 0.0002 dB at 176.4 and 192 kHz, everywhere.

**XG-7001:** the 176.4 and 192 kHz filters are within 0.00015 dB of the 96 kHz one from 20 Hz
to 48 kHz.

The full tables are in [`results/check_levels.txt`](results/check_levels.txt).

## The scripts

They need Python 3 with numpy and scipy.

| Script | What it does |
|---|---|
| `curves.py` | The analog curves, a digital filter's response, and the level comparison. The others import it. |
| `filters.py` | The numbers. |
| `search.py` | Works a filter's numbers out by Wurcer's method. Run as it is, it does every search for 192 kHz again and says how far each lands from `filters.py`; `search.py 176400` does the same for 176.4 kHz. The treble search starts from 62 points; one of them is the chosen answer, so that a rerun shows nothing better is found. |
| `search_longer.py` | Works out the 96 kHz treble filter, which has four poles and four zeros, by the same method. Run as it is, it does that search again, says how far it lands from `filters.py`, and shows it beside a two-and-two filter over the same range and beside the 20 kHz fit, Wurcer's published one. |
| `carry_xg7001.py` | Makes the 176.4 and 192 kHz XG-7001 filters from the 96 kHz one and compares each with it. |
| `check_levels.py` | Level against the analog curve, by region, for every filter at every rate, and the 192 kHz treble filters side by side. |
| `check_signals.py` | Runs each filter and its inverse on tones, an impulse, noise and a 5-minute signal, and against the same sum done with 40-digit numbers. `check_signals.py 176400` or `96000` for the other rates. |

`results/` holds what each printed on 2026-12-14.

## The found scripts

`found/` holds the scripts and write-ups from 2025 and 2026 that the 192 kHz bass and the
Ortofon numbers came from. They are as they were
written then, apart from edits to their text and corrections to the published numbers that
two of them list.

| File | What it is |
|---|---|
| `riaa_192k_optimizer.py` | Works out a 192 kHz bass and treble filter, fitted from 20 Hz to 20 kHz |
| `RIAA_192kHz_Biquads.md` | That script's result, written up |
| `riaa_biquad_optimizer.py` | The same for 96, 192, 384 and 768 kHz, and a single filter for the whole curve |
| `wurcer_riaa_gen.py` | A later generator for any rate |
| `RIAA_Biquad_Methodology-2.md` | A write-up of the method |
| `double_lf_biquad_optimizer.py` | Works out the doubled-turnover (Ortofon) filter for 96, 192 and 384 kHz |

Each draws a picture and then waits for its window to be closed. To run one without that:

```bash
MPLBACKEND=Agg python3 found/riaa_192k_optimizer.py
```

### What the found scripts give

Run again on 2026-12-14:

- `riaa_192k_optimizer.py` gives the numbers in `RIAA_192kHz_Biquads.md` again, digit for
  digit. Its bass filter is the one in `filters.py`, scaled to 0 dB at 1 kHz. Its treble
  filter is good and was not chosen: it is 0.014 dB off at 48 kHz and 0.019 dB at 50 kHz.
- `riaa_biquad_optimizer.py` and `wurcer_riaa_gen.py` each give a different 192 kHz treble
  filter. Up to 20 kHz all three are within 0.0005 dB of the curve. At 50 kHz they are off by
  0.046 dB and 0.104 dB.
- `riaa_biquad_optimizer.py` gives Wurcer's published single 192 kHz filter (his Table a-1)
  again to five digits or better.
- `double_lf_biquad_optimizer.py` gives the 96 kHz Ortofon numbers again, digit for digit.
- `search.py`, written without those scripts, lands on the same bass turnover frequencies to
  eight digits (50.048713 Hz and 500.47605 Hz) and the same doubled ones (100.09736 Hz and
  1000.8850 Hz).

A note on `RIAA_Biquad_Methodology-2.md`: it says the 96 kHz numbers match Wurcer's published
ones. They do, with one thing to know. In the article's tables (b-2 for the treble, b-3 for
the bass), the RIAA row's pole and zero frequencies give the 96 kHz design, but the
coefficients and the gain printed beside them are those frequencies worked out at 48 kHz. The
96 kHz numbers in `filters.py` are the frequencies worked out at 96 kHz.

## Not here

Wurcer's article and his Python library are not in this repository.

## Not known

Where the 96 kHz `xg7001` numbers came from, and what curve they were meant to copy. Read as
a filter they are a plain bass boost: 250 Hz, leveling off at 2.5 Hz, 40 dB at the bottom.

## License

This project's own code and documentation are licensed under the Common Public Attribution
License 1.0 (CPAL-1.0). See the [LICENSE](LICENSE) file for details.

That license does not extend to the work of others. The filter design method and the published
coefficients credited here to Scott Wurcer come from his article "Record replay RIAA correction
in the digital domain", Linear Audio Volume 10 (2015). The article, its tables and all other
third-party material referred to in this repository remain the property of their respective
owners, and no rights in them are granted here. Product, record and company names, Ortofon and
Denon's XG-7001 among them, are the property of their respective owners and are used only to
identify the records the filters are for.
