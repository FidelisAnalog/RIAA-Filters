# RIAA Digital Filter Design: Wurcer's Biquad Methodology

## Overview

This document explains the theory and implementation of digital RIAA playback (de-emphasis) filters using Scott Wurcer's biquad optimization methodology from Linear Audio Volume 10 (2015). The accompanying `wurcer_riaa_gen_new.py` script generates optimized IIR biquad coefficients for any sample rate.

---

## 1. The RIAA Equalization Curve

### 1.1 Historical Background

The RIAA (Recording Industry Association of America) equalization curve was standardized in 1954 to address two fundamental limitations of vinyl records:

1. **Low-frequency groove excursion**: Bass frequencies require large groove excursions that would cause adjacent grooves to overlap
2. **High-frequency noise**: The vinyl medium has inherently high surface noise at high frequencies

The solution: apply pre-emphasis during recording (cut bass, boost treble) and the inverse de-emphasis during playback (boost bass, cut treble).

### 1.2 The Three Time Constants

The RIAA curve is defined by three time constants:

| Time Constant | Frequency | Role |
|---------------|-----------|------|
| τ₁ = 3180 µs | 50.05 Hz | Low-frequency turnover |
| τ₂ = 318 µs | 500.5 Hz | Mid-frequency shelf |
| τ₃ = 75 µs | 2122 Hz | High-frequency rolloff |

The analog transfer function for **playback** (de-emphasis) is:

```
         1 + jωτ₂
H(s) = ─────────────────────
       (1 + jωτ₁)(1 + jωτ₃)
```

This produces:
- +19.3 dB boost at 20 Hz (relative to 1 kHz)
- 0 dB at 1 kHz (reference)
- -19.6 dB cut at 20 kHz

### 1.3 Pole-Zero Structure

For the **recording** curve (pre-emphasis):
- Zeros at 50.05 Hz and 2122 Hz
- Poles at 500.5 Hz and ∞

For **playback** (de-emphasis) — the inverse:
- Poles at 50.05 Hz and 2122 Hz  
- Zeros at 500.5 Hz and ∞

The "infinite" pole/zero is what makes digital implementation interesting.

---

## 2. The Digital Implementation Challenge

### 2.1 The Bilinear Transform

The standard method for converting analog filters to digital is the bilinear transform:

```
       2   1 - z⁻¹
s = ─── · ────────
       T   1 + z⁻¹
```

where T = 1/fs (sample period).

This maps the entire analog frequency axis (0 to ∞) onto the digital frequency axis (0 to fs/2). The mapping is nonlinear, causing **frequency warping**:

```
              fs        ω_digital
f_analog = ───── · tan(─────────)
              π            2
```

### 2.2 The Problem with RIAA

For RIAA, we have critical frequencies at 50, 500, and 2122 Hz. After bilinear transformation at 96 kHz:

| Analog (Hz) | Digital (Hz) | Error |
|-------------|--------------|-------|
| 50.05 | 50.05 | 0.00% |
| 500.5 | 500.5 | 0.01% |
| 2122 | 2122 | 0.08% |

The warping is minimal for audio frequencies when fs >> 20 kHz. But there's a bigger problem: **what happens to the "infinite" pole/zero?**

In the analog domain, the infinite pole creates a flat response approaching DC. In the digital domain, the bilinear transform maps infinity to the Nyquist frequency (fs/2). A pole or zero at Nyquist creates a response that rises or falls toward fs/2, distorting the audio band response.

### 2.3 Wurcer's Insight: The Auxiliary Pole

Wurcer's key insight: **Don't place the auxiliary pole at Nyquist.** Instead, optimize its location to minimize the error across the audio band (20 Hz - 20 kHz).

By treating the auxiliary pole frequency as a free parameter, we can compensate for the cumulative effects of:
1. Bilinear transform frequency warping
2. The forced mapping of "infinity" to a finite frequency
3. Interaction between the filter's poles and zeros

---

## 3. Single Biquad Implementation

### 3.1 Structure

A single biquad (second-order IIR section) has the transfer function:

```
       b₀ + b₁z⁻¹ + b₂z⁻²
H(z) = ────────────────────
       a₀ + a₁z⁻¹ + a₂z⁻²
```

For RIAA playback, we need:
- **Two zeros** (numerator roots): one at ~500 Hz (RIAA), one auxiliary
- **Two poles** (denominator roots): at ~50 Hz and ~2122 Hz (RIAA)

### 3.2 The Optimization Problem

Wurcer formulates this as a minimax optimization:

```
minimize: max|H_target(f) - H_actual(f)|  for f ∈ [20 Hz, 20 kHz]
```

Or equivalently, minimize the peak-to-peak error across the audio band.

The optimization variables are scaling factors for each pole/zero frequency:
```
zeros = [F₂ × x₀, (fs/2) × x₁]
poles = [F₁ × x₂, F₃ × x₃]
```

Starting from nominal values (x = [1, 1, 1, 1]), the optimizer adjusts these ratios to minimize the error.

### 3.3 Why Peak-to-Peak Error?

Wurcer chose peak-to-peak (ptp) error rather than RMS or maximum absolute error because:

1. **It captures the shape error**: A filter with constant 5 mdB offset has 0 ptp error — it's just a gain difference
2. **Practical relevance**: What matters for audio is the relative response across the band, not absolute gain
3. **Optimization stability**: ptp error creates a smooth optimization landscape

### 3.4 Single Biquad Results

| Sample Rate | Magnitude Error | Phase Error | Notes |
|-------------|-----------------|-------------|-------|
| 96 kHz | 11.5 mdB | 0.67° | Wurcer's target |
| 192 kHz | 0.67 mdB | 0.08° | Excellent |
| 384 kHz | 0.05 mdB | 0.01° | Near-perfect |
| 768 kHz | 0.00 mdB | 0.00° | Perfect |

At 96 kHz, ~11 mdB error is acceptable for many applications but may be audible in critical listening. The error increases at lower sample rates (44.1/48 kHz single biquads have 200-400 mdB error — unusable).

### 3.5 Coefficient Convention

For **single biquad playback**, use `scipy.signal.freqz(a, b)` or `lfilter(a, b, x)`:

- `a` = numerator coefficients (contains the transfer function zeros)
- `b` = denominator coefficients (contains the transfer function poles)

This matches Wurcer's published convention where his 'a' row is the feedforward path.

---

## 4. Dual Biquad Implementation

### 4.1 Why Two Sections?

The single biquad must handle:
- The 50 Hz / 500 Hz bass shelf (~19 dB range)
- The 2122 Hz treble rolloff (~19 dB range)
- Both with only one auxiliary pole for compensation

By splitting into two sections, each biquad handles one part of the RIAA curve with its own auxiliary pole:

1. **High-cut section**: Handles the 2122 Hz (75 µs) treble rolloff
2. **Low-shelf section**: Handles the 50 Hz / 500 Hz (3180 µs / 318 µs) bass shelf

### 4.2 High-Cut Section Structure

Target response (just the treble rolloff portion):
```
H_hc(f) = 1 / √(1 + (2πf·τ₃)²)
```

For playback, this section needs:
- **Zeros**: One at ~2122 Hz (creates the rolloff), one auxiliary
- **Poles**: Two auxiliary (both above audio band)

The zeros at 2122 Hz and auxiliary create the treble cut. The auxiliary poles flatten the response at low frequencies.

### 4.3 Low-Shelf Section Structure

Target response (just the bass shelf portion):
```
H_ls(f) = √[(1 + (2πf·τ₂)²) / (1 + (2πf·τ₁)²)]
```

For playback:
- **Zeros**: One at ~50 Hz (RIAA), one auxiliary  
- **Poles**: One at ~500 Hz (RIAA), one auxiliary

### 4.4 Dual Biquad Results

| Sample Rate | Magnitude Error | Phase Error |
|-------------|-----------------|-------------|
| 96 kHz | 0.02 mdB | 0.41° |
| 192 kHz | 0.60 mdB | 0.08° |
| 384 kHz | 0.02 mdB | 0.01° |
| 768 kHz | 0.00 mdB | 0.00° |

At 96 kHz, the dual biquad achieves **0.02 mdB** — a 500× improvement over the single biquad's 11.5 mdB.

### 4.5 Coefficient Convention for Dual Biquad

**Critical difference from single biquad**: For dual biquad playback, use `freqz(b, a)` or `lfilter(b, a, x)` for each section.

This is because Wurcer's Appendix 1b publishes dual biquad coefficients for **recording** (pre-emphasis). To get playback, you must invert each section by swapping numerator and denominator.

The script handles this internally — the output coefficients are ready for playback use with `freqz(b, a)`.

---

## 5. The Magnitude-Phase Tradeoff

### 5.1 All-Pass Decomposition

Any causal filter can be decomposed into:
```
H(z) = H_min(z) · H_ap(z)
```

Where:
- `H_min(z)` is the minimum-phase component (determines magnitude response)
- `H_ap(z)` is an all-pass component (unity magnitude, adds phase shift)

The RIAA analog filter is minimum-phase. A perfect digital implementation would also be minimum-phase.

### 5.2 Why Phase Error Occurs

The bilinear transform preserves the minimum-phase property, but the frequency warping affects both magnitude and phase. When we optimize for magnitude (as Wurcer does), we accept that phase will have some residual error.

Wurcer's approach:
1. Optimize for minimum magnitude error
2. Verify that phase error remains acceptable (~3° target)

### 5.3 Phase Error Measurement

Phase error is measured after removing linear delay:
```
phase_error = phase_digital - phase_analog - (group_delay × ω)
```

The linear delay subtraction removes the constant sample delay inherent in any causal digital filter. What remains is the phase distortion.

### 5.4 Practical Impact

For RIAA playback:
- **< 1° phase error**: Inaudible
- **1-3° phase error**: May be audible in A/B comparison
- **> 3° phase error**: Potentially audible

The dual biquad at 96 kHz achieves 0.41° — well within the inaudible range.

---

## 6. Implementation Details

### 6.1 The Bilinear Z Transform

Converting s-domain frequency to z-domain pole/zero location:

```python
def bilinear_z(f_hz, fs):
    """Map analog frequency to z-plane location"""
    if f_hz == inf:
        return -1.0  # Nyquist maps to z = -1
    return ((fs/pi) - f_hz) / ((fs/pi) + f_hz)
```

### 6.2 Computing Coefficients from Poles/Zeros

```python
# For single biquad playback: H = a(z)/b(z)
z_zeros = [bilinear_z(z, fs) for z in zeros_hz]
z_poles = [bilinear_z(p, fs) for p in poles_hz]
a = poly(z_zeros)  # Numerator (zeros of H)
b = poly(z_poles)  # Denominator (poles of H)

# For dual biquad playback: H = b(z)/a(z) per section
b = poly(z_poles)  # Numerator (poles become zeros after inversion)
a = poly(z_zeros)  # Denominator (zeros become poles after inversion)
```

### 6.3 Optimization Algorithm

The script uses scipy's `brute` + `fmin`:

1. **Brute force grid search**: Evaluate error on a 15×15×15×15 grid of parameter combinations
2. **Nelder-Mead refinement**: Starting from the best grid point, refine to local minimum

This two-stage approach balances global search (avoiding local minima) with precision.

### 6.4 Direct Form 1 Implementation

To apply the filter in code:

```python
# Single biquad
y[n] = a[0]*x[n] + a[1]*x[n-1] + a[2]*x[n-2] - b[1]*y[n-1] - b[2]*y[n-2]

# Dual biquad (cascade)
# Stage 1: high-cut
y1[n] = b[0]*x[n] + b[1]*x[n-1] + b[2]*x[n-2] - a[1]*y1[n-1] - a[2]*y1[n-2]
# Stage 2: low-shelf  
y2[n] = b[0]*y1[n] + b[1]*y1[n-1] + b[2]*y1[n-2] - a[1]*y2[n-1] - a[2]*y2[n-2]
```

Note the sign convention: feedback coefficients are subtracted.

---

## 7. Wurcer's Published Coefficients

### 7.1 Single Biquad (from main article)

**96 kHz:**
```
a = [1.0, -0.8535323, -0.1104603]
b = [1.0, -1.866634,   0.8670602]
```

**192 kHz:**
```
a = [1.0, -0.8796912, -0.1023703]
b = [1.0, -1.931263,   0.9313725]
```

### 7.2 Dual Biquad (from Appendix 1b)

**96 kHz High-cut (-13.73dB RIAA):**
```
a = [1.0, -0.66168391, -0.18158841]
b = [1.0,  0.3655731,   0.01499662]
```

**96 kHz Low-shelf (50.05/500.5 Hz RIAA):**
```
a = [1.0, -0.60450091, -0.39094593]
b = [1.0, -0.57552742, -0.37960478]
```

**Important**: Appendix 1b coefficients are for **recording** (pre-emphasis). For playback, swap a↔b when calling freqz/lfilter.

### 7.3 192 kHz Anomaly

Wurcer's published 192 kHz single biquad coefficients produce ~21 mdB error, not the expected ~0.7 mdB. This appears to be a transcription or calculation error in the original publication. Our independently generated coefficients achieve the correct 0.67 mdB.

---

## 8. Choosing Single vs Dual Biquad

### 8.1 Decision Factors

| Factor | Single Biquad | Dual Biquad |
|--------|---------------|-------------|
| Computational cost | 5 multiplies/sample | 10 multiplies/sample |
| 96 kHz accuracy | 11.5 mdB | 0.02 mdB |
| 192+ kHz accuracy | < 1 mdB | < 1 mdB |
| Implementation complexity | Simpler | Two cascaded sections |

### 8.2 Recommendations

- **fs ≥ 192 kHz**: Single biquad is sufficient (< 1 mdB error)
- **fs = 96 kHz, critical listening**: Use dual biquad
- **fs = 96 kHz, general use**: Single biquad acceptable
- **fs < 88.2 kHz**: Neither single nor dual biquad achieves acceptable accuracy; use higher-order filters (4+ poles) or upsample first

### 8.3 Why Not Always Use Dual?

At very high sample rates (384+ kHz), both approaches achieve essentially 0 mdB error. The dual biquad's extra complexity provides no benefit. The single biquad is computationally cheaper and numerically more stable (fewer cascaded sections means less accumulated rounding error).

---

## 9. Script Usage

### 9.1 Command Line Interface

```bash
python wurcer_riaa_gen_new.py [--fs FS] [--gain GAIN] [--inverse]

Options:
  --fs FS      Sample rate in Hz (default: 96000)
  --gain GAIN  Gain at 1kHz in dB (default: 0)
  --inverse    Generate recording curve (pre-emphasis) instead of playback

Examples:
  python wurcer_riaa_gen_new.py --fs 96000                 # Playback, 0dB @ 1kHz
  python wurcer_riaa_gen_new.py --fs 96000 --gain 18.6     # Playback, +18.6dB @ 1kHz
  python wurcer_riaa_gen_new.py --fs 192000 --inverse      # Recording curve
```

### 9.2 Gain Normalization and Splitting

By default (`--gain 0`), the output is normalized to 0 dB at 1 kHz. If you specify a non-zero gain, the curve shifts so you get that gain at the 1 kHz reference point.

For the dual biquad, Appendix 1b recommends splitting the gain adjustment evenly, in dB, between the two sections, by scaling each section's `b` coefficients.

The script implements this:
1. Compute each section's inherent gain at 1 kHz
2. Calculate the total adjustment needed: `desired_gain - inherent_gain`
3. Split that adjustment evenly (in dB) between HC and LS sections

### 9.3 Inverse (Recording) Mode

The `--inverse` flag generates pre-emphasis coefficients by swapping numerator and denominator. The transfer function inverts:

- Playback: H(z) = B(z)/A(z)
- Recording: H(z) = A(z)/B(z)

Gain scaling is always applied to the numerator (whichever coefficient set ends up there after the swap).

### 9.4 Basic Python Usage

```python
from wurcer_riaa_gen_new import generate_riaa

# Generate coefficients for 96 kHz
result = generate_riaa(96000)

# Access single biquad
a_single = result['single']['a']
b_single = result['single']['b']

# Access dual biquad
hc_a = result['dual']['high_cut']['a']
hc_b = result['dual']['high_cut']['b']
ls_a = result['dual']['low_shelf']['a']
ls_b = result['dual']['low_shelf']['b']
```

### 9.5 Applying the Filter

```python
from scipy.signal import lfilter

# Single biquad playback
y = lfilter(a_single, b_single, x)

# Dual biquad playback (cascade)
y = lfilter(hc_b, hc_a, x)   # High-cut first
y = lfilter(ls_b, ls_a, y)   # Then low-shelf
```

### 9.6 Verification

The script automatically verifies generated coefficients against:
1. The analog RIAA prototype (magnitude and phase)
2. Wurcer's published coefficients (when available)

Output includes error metrics and Wurcer coefficient differences.

---

## 10. Key Learnings Summary

1. **The "infinite" pole problem**: Analog RIAA has a pole at infinity; digital implementation must place this somewhere finite. Wurcer's insight: optimize its location rather than defaulting to Nyquist.

2. **Peak-to-peak optimization**: Minimizing ptp error captures shape accuracy while ignoring irrelevant gain offsets.

3. **Single vs dual tradeoff**: Single biquad trades accuracy for simplicity; dual biquad achieves near-perfect accuracy by dedicating each section to one part of the RIAA curve.

4. **Sample rate matters**: At 96 kHz, you're fighting bilinear transform warping. At 384+ kHz, the problem essentially disappears.

5. **Coefficient conventions differ**: Single biquad uses `freqz(a, b)`; dual biquad uses `freqz(b, a)`. This reflects that Wurcer published dual coefficients for recording, requiring inversion for playback.

6. **Phase follows magnitude**: Optimize for magnitude; phase error will be acceptable if magnitude error is small.

7. **Verify everything**: Wurcer's 192 kHz single biquad coefficients contain an error. Always verify against the analog prototype.

---

## References

1. Wurcer, S. (2015). "Record replay RIAA correction in the digital domain." *Linear Audio*, Volume 10.

2. RIAA Engineering Standards Committee (1954). "Dimensional Standards for Disc Phonograph Records."

3. Orban, R. (1970s). Phono preamplifier designs with passive RIAA networks.

4. Lipshitz, S. & Vanderkooy, J. "Digital Audio Filtering" — analysis of bilinear transform limitations.

---

*Document generated alongside wurcer_riaa_gen_new.py*
*Verified against Wurcer's published coefficients and analog RIAA prototype*
