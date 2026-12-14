# 192 kHz Separate Bass/Treble RIAA Biquad Coefficients

## Validation Results

The coefficient computation was validated against Scott Wurcer's published values from Linear Audio Vol 10:

**96 kHz coefficients match within 10⁻⁹** - essentially floating point precision

**192 kHz single biquad (Appendix 1a) matches within 10⁻⁹**

---

## 192 kHz Separate Biquad Coefficients

These coefficients achieve **maximum combined error of 0.000053 dB** (53 µdB) vs ideal RIAA, which is ~100x better than the typical 0.005 dB target.

---

### HIGH FREQUENCY (TREBLE) BIQUAD - Apply First

**Z-domain pole/zero frequencies:**
```
poles = [2121.1848860346, 64312.6855654033]
zeros = [58540.7033183149, 88125.0270939742]
```

**Biquad coefficients:**
```
a coefficients = [1.0, -0.90742265176946, -0.02378011935447]
b coefficients = [1.0,  0.15946158403589, -0.00389437400453]
```

**Gain at 1kHz = 23.6335182428 dB**

---

### LOW FREQUENCY (BASS) BIQUAD - Apply Second

**Z-domain pole/zero frequencies:**
```
poles = [50.0487129078, 138753.7252552987]
zeros = [500.4760535040, 138755.2537514637]
```

**Biquad coefficients:**
```
a coefficients = [1.0, -0.60991836665895, -0.38780944269036]
b coefficients = [1.0, -0.59530518014024, -0.38213943903776]
```

**Gain at 1kHz = 0.8960364488 dB**

---

## Usage Notes

1. **Filter Order**: Apply HIGH FREQUENCY (treble) biquad first, then LOW FREQUENCY (bass) biquad

2. **Combined Gain at 1kHz**: 24.5295546916 dB

3. **Filter structure**: Direct Form 1 IIR biquad (per Wurcer article Fig. 8)
   ```
   y[n] = b₀·x[n] + b₁·x[n-1] + b₂·x[n-2] - a₁·y[n-1] - a₂·y[n-2]
   ```

4. **Coefficient convention**: 
   - `a` coefficients are the denominator (feedback/poles)
   - `b` coefficients are the numerator (feedforward/zeros)
   - `a₀` is normalized to 1.0

---

## Error Analysis (20 Hz - 20 kHz)

| Freq (Hz) | Ideal RIAA (dB) | 192k Biquads (dB) | Error (dB) |
|-----------|-----------------|-------------------|------------|
| 20        | +19.2741        | +19.2742          | +0.000020  |
| 50        | +16.9457        | +16.9457          | +0.000020  |
| 100       | +13.0885        | +13.0885          | +0.000020  |
| 200       | +8.2195         | +8.2195           | +0.000019  |
| 500       | +2.6476         | +2.6476           | +0.000014  |
| 1000      | 0.0000          | -0.0000           | -0.000000  |
| 2000      | -2.5885         | -2.5886           | -0.000030  |
| 5000      | -8.2096         | -8.2097           | -0.000051  |
| 10000     | -13.7343        | -13.7343          | -0.000004  |
| 15000     | -17.1569        | -17.1569          | +0.000019  |
| 20000     | -19.6203        | -19.6204          | -0.000053  |

**Maximum error: 0.000053 dB** (53 microdB)

---

## For SoX Usage

```bash
sox input.wav output.wav \
  biquad 1 -0.90742265176946 -0.02378011935447 1 0.15946158403589 -0.00389437400453 \
  biquad 1 -0.60991836665895 -0.38780944269036 1 -0.59530518014024 -0.38213943903776
```

## For miniDSP (note sign inversion on a₁, a₂)

**HF Biquad:**
```
a0 = 1.0
a1 = 0.90742265176946   (inverted)
a2 = 0.02378011935447   (inverted)
b0 = 1.0
b1 = 0.15946158403589
b2 = -0.00389437400453
```

**LF Biquad:**
```
a0 = 1.0
a1 = 0.60991836665895   (inverted)
a2 = 0.38780944269036   (inverted)
b0 = 1.0
b1 = -0.59530518014024
b2 = -0.38213943903776
```

---

## Reference

Based on methodology from:
- Scott Wurcer, "Record replay RIAA correction in the digital domain", Linear Audio Volume 10
- Appendix 1b: IIR Filter Coefficients for Archival Record Restoration

RIAA time constants:
- τ₁ = 3180 µs → f₁ = 50.048724 Hz (pole)
- τ₂ = 318 µs → f₂ = 500.48724 Hz (zero)  
- τ₃ = 75 µs → f₃ = 2122.0659 Hz (pole)
