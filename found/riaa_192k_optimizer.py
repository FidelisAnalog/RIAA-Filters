"""
192 kHz RIAA Biquad Optimizer - Fixed Version
"""

from scipy.optimize import brute, minimize
from numpy import *
import matplotlib.pyplot as plt

# Core functions
def dB(x):
    return 20*log10(abs(x))

def z_from_f(f, fs):
    out = []
    for x in f:
        if x == inf:
            out.append(-1.) 
        else:
            out.append(((fs/pi)-x)/((fs/pi)+x))
    return out

def Fs_at_f(Poles, Zeros, f, norm=0):
    ans = 1.
    for z in Zeros:
        if z == inf:
            ans = ans * 1.0
        else:
            ans = ans * (z + 1j*f)
    for p in Poles:
        if p == inf:
            ans = ans * 1.0
        else:
            ans = ans / (p + 1j*f)
    if norm:
        ans = ans / max(abs(ans))
    return ans

def Fz_at_f(Poles, Zeros, f, fs, norm=0):
    omega = 2*pi*f/fs
    ans = 1.
    for z in Zeros:
        ans = ans * (exp(omega*1j) - z_from_f([z], fs)[0])
    for p in Poles:
        ans = ans / (exp(omega*1j) - z_from_f([p], fs)[0])
    if norm:
        ans = ans / max(abs(ans))
    return ans

def compute_biquad_coefficients(poles, zeros, fs):
    z_poles = z_from_f(poles, fs)
    z_zeros = z_from_f(zeros, fs)
    a = poly(z_poles)
    b = poly(z_zeros)
    b = b / a[0]
    a = a / a[0]
    Hz_1k = Fz_at_f(poles, zeros, 1000., fs)
    gain_1k_dB = dB(Hz_1k)
    return a, b, gain_1k_dB

# RIAA parameters
RIAA_POLE_1 = 50.048724      
RIAA_POLE_2 = 2122.0659      
RIAA_ZERO_1 = 500.48724      
RIAA_POLES = [RIAA_POLE_1, RIAA_POLE_2]
RIAA_ZEROS = [RIAA_ZERO_1, inf]

fs_192 = 192000.

# Frequency array for optimization
flog = linspace(log10(20), log10(20000), 400)
f = 10.0 ** flog

# Target responses
target_hf = dB(Fs_at_f([RIAA_POLE_2], [inf], f))
target_hf = target_hf - dB(Fs_at_f([RIAA_POLE_2], [inf], 1000.))

target_lf = dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], f))
target_lf = target_lf - dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], 1000.))

print("="*70)
print("192 kHz RIAA Biquad Optimizer")
print("="*70)

# =============================================================================
# HIGH FREQUENCY OPTIMIZATION
# =============================================================================

print("\n--- HIGH FREQUENCY (Treble) Biquad ---\n")

def hf_error(x):
    pole1, pole2, zero1, zero2 = x
    Poles = [pole1, pole2]
    Zeros = [zero1, zero2]
    
    try:
        Hz = dB(Fz_at_f(Poles, Zeros, f, fs_192))
        Hz = Hz - dB(Fz_at_f(Poles, Zeros, 1000., fs_192))
        err = ptp(target_hf - Hz)
        return err if isfinite(err) else 1e10
    except:
        return 1e10

# Search based on scaling from 96kHz pattern
# 96k HF: poles=[2118.6, 46671] zeros=[33577.7, 59118.3]
# Scale: 192/96 = 2x for high-freq components
print("Phase 1: Grid search...")
ranges_hf = (
    slice(2100, 2150, 5),      # pole1: around 2122
    slice(60000, 80000, 2000), # pole2
    slice(55000, 75000, 2000), # zero1
    slice(80000, 110000, 3000) # zero2
)

result_hf_coarse = brute(hf_error, ranges_hf, finish=None)
print(f"  Grid search error: {hf_error(result_hf_coarse):.6f} dB")

print("Phase 2: Local refinement...")
result_hf = minimize(hf_error, result_hf_coarse, method='Nelder-Mead',
                     options={'maxiter': 10000, 'xatol': 0.01, 'fatol': 1e-9})

poles_192k_hf = [result_hf.x[0], result_hf.x[1]]
zeros_192k_hf = [result_hf.x[2], result_hf.x[3]]
a_hf, b_hf, gain_hf = compute_biquad_coefficients(poles_192k_hf, zeros_192k_hf, fs_192)

print(f"  Final error: {hf_error(result_hf.x):.8f} dB")
print(f"\nHF Results:")
print(f"  poles = [{poles_192k_hf[0]:.8f}, {poles_192k_hf[1]:.8f}]")
print(f"  zeros = [{zeros_192k_hf[0]:.8f}, {zeros_192k_hf[1]:.8f}]")
print(f"  a = [1.0, {a_hf[1]:.12f}, {a_hf[2]:.12f}]")
print(f"  b = [1.0, {b_hf[1]:.12f}, {b_hf[2]:.12f}]")
print(f"  Gain at 1kHz = {gain_hf:.8f} dB")

# =============================================================================
# LOW FREQUENCY OPTIMIZATION
# =============================================================================

print("\n--- LOW FREQUENCY (Bass) Biquad ---\n")

def lf_error(x):
    pole1, pole2, zero1, zero2 = x
    Poles = [pole1, pole2]
    Zeros = [zero1, zero2]
    
    try:
        Hz = dB(Fz_at_f(Poles, Zeros, f, fs_192))
        Hz = Hz - dB(Fz_at_f(Poles, Zeros, 1000., fs_192))
        err = ptp(target_lf - Hz)
        return err if isfinite(err) else 1e10
    except:
        return 1e10

# Search based on scaling from 96kHz pattern
# 96k LF: poles=[50.05, 70000] zeros=[500.46, 70002]
# Scale: 192/96 = 2x for high-freq components
print("Phase 1: Grid search...")
ranges_lf = (
    slice(49.5, 51.0, 0.15),     # pole1: around 50
    slice(130000, 150000, 2000), # pole2
    slice(499.5, 502.0, 0.25),   # zero1: around 500.5
    slice(130000, 150000, 2000)  # zero2
)

result_lf_coarse = brute(lf_error, ranges_lf, finish=None)
print(f"  Grid search error: {lf_error(result_lf_coarse):.6f} dB")

print("Phase 2: Local refinement...")
result_lf = minimize(lf_error, result_lf_coarse, method='Nelder-Mead',
                     options={'maxiter': 10000, 'xatol': 0.0001, 'fatol': 1e-10})

poles_192k_lf = [result_lf.x[0], result_lf.x[1]]
zeros_192k_lf = [result_lf.x[2], result_lf.x[3]]
a_lf, b_lf, gain_lf = compute_biquad_coefficients(poles_192k_lf, zeros_192k_lf, fs_192)

print(f"  Final error: {lf_error(result_lf.x):.8f} dB")
print(f"\nLF Results:")
print(f"  poles = [{poles_192k_lf[0]:.8f}, {poles_192k_lf[1]:.8f}]")
print(f"  zeros = [{zeros_192k_lf[0]:.8f}, {zeros_192k_lf[1]:.8f}]")
print(f"  a = [1.0, {a_lf[1]:.12f}, {a_lf[2]:.12f}]")
print(f"  b = [1.0, {b_lf[1]:.12f}, {b_lf[2]:.12f}]")
print(f"  Gain at 1kHz = {gain_lf:.8f} dB")

# =============================================================================
# COMBINED VERIFICATION
# =============================================================================

print("\n" + "="*70)
print("Combined Response Verification")
print("="*70)

f_test = array([20., 50., 100., 200., 500., 1000., 2000., 5000., 10000., 15000., 20000.])

# Ideal RIAA
Hs_ideal = dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, f_test))
Hs_ideal = Hs_ideal - dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, 1000.))

# Combined biquads
Hz_hf = dB(Fz_at_f(poles_192k_hf, zeros_192k_hf, f_test, fs_192))
Hz_hf = Hz_hf - dB(Fz_at_f(poles_192k_hf, zeros_192k_hf, 1000., fs_192))
Hz_lf = dB(Fz_at_f(poles_192k_lf, zeros_192k_lf, f_test, fs_192))
Hz_lf = Hz_lf - dB(Fz_at_f(poles_192k_lf, zeros_192k_lf, 1000., fs_192))
Hz_combined = Hz_hf + Hz_lf

print(f"\n{'Freq (Hz)':<10} {'Ideal (dB)':<12} {'192k (dB)':<12} {'Error (dB)':<12}")
print("-" * 46)
for i, freq in enumerate(f_test):
    error = Hz_combined[i] - Hs_ideal[i]
    print(f"{freq:<10.0f} {Hs_ideal[i]:<+12.4f} {Hz_combined[i]:<+12.4f} {error:<+12.6f}")

max_error = max(abs(Hz_combined - Hs_ideal))
print(f"\nMaximum absolute error: {max_error:.6f} dB")
print(f"(Target: < 0.005 dB)")

# =============================================================================
# PLOTS
# =============================================================================

f_plot = 10.0 ** linspace(log10(20), log10(20000), 500)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('192 kHz Separate Bass/Treble RIAA Biquads', fontsize=14)

# HF biquad
ax = axes[0, 0]
Hz_hf_plot = dB(Fz_at_f(poles_192k_hf, zeros_192k_hf, f_plot, fs_192))
Hz_hf_plot = Hz_hf_plot - dB(Fz_at_f(poles_192k_hf, zeros_192k_hf, 1000., fs_192))
target_hf_plot = dB(Fs_at_f([RIAA_POLE_2], [inf], f_plot))
target_hf_plot = target_hf_plot - dB(Fs_at_f([RIAA_POLE_2], [inf], 1000.))
ax.semilogx(f_plot, target_hf_plot, 'k--', label='Target (RIAA HF)', linewidth=2)
ax.semilogx(f_plot, Hz_hf_plot, 'b-', label='192k HF Biquad', linewidth=1.5)
ax.set_title('High Frequency (Treble) Biquad')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Magnitude (dB)')
ax.legend()
ax.grid(True, which='both')
ax.set_xlim([20, 20000])

# LF biquad
ax = axes[0, 1]
Hz_lf_plot = dB(Fz_at_f(poles_192k_lf, zeros_192k_lf, f_plot, fs_192))
Hz_lf_plot = Hz_lf_plot - dB(Fz_at_f(poles_192k_lf, zeros_192k_lf, 1000., fs_192))
target_lf_plot = dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], f_plot))
target_lf_plot = target_lf_plot - dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], 1000.))
ax.semilogx(f_plot, target_lf_plot, 'k--', label='Target (RIAA LF)', linewidth=2)
ax.semilogx(f_plot, Hz_lf_plot, 'r-', label='192k LF Biquad', linewidth=1.5)
ax.set_title('Low Frequency (Bass) Biquad')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Magnitude (dB)')
ax.legend()
ax.grid(True, which='both')
ax.set_xlim([20, 20000])

# Combined response
ax = axes[1, 0]
Hs_ideal_plot = dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, f_plot))
Hs_ideal_plot = Hs_ideal_plot - dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, 1000.))
Hz_combined_plot = Hz_hf_plot + Hz_lf_plot
ax.semilogx(f_plot, Hs_ideal_plot, 'k--', label='Ideal RIAA', linewidth=2)
ax.semilogx(f_plot, Hz_combined_plot, 'g-', label='192k Combined', linewidth=1.5)
ax.set_title('Combined Response vs Ideal RIAA')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Magnitude (dB)')
ax.legend()
ax.grid(True, which='both')
ax.set_xlim([20, 20000])

# Error plot
ax = axes[1, 1]
error_plot = Hz_combined_plot - Hs_ideal_plot
ax.semilogx(f_plot, error_plot, 'r-', linewidth=1.5)
ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
ax.axhline(y=0.005, color='g', linestyle=':', linewidth=1, label='±0.005 dB')
ax.axhline(y=-0.005, color='g', linestyle=':', linewidth=1)
ax.set_title(f'Combined Error vs Ideal RIAA (max: {max(abs(error_plot)):.4f} dB)')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Error (dB)')
ax.legend()
ax.grid(True, which='both')
ax.set_xlim([20, 20000])

plt.tight_layout()
plt.savefig('riaa_192k_final.png', dpi=150, bbox_inches='tight')
print(f"\nPlot saved: riaa_192k_final.png")

# =============================================================================
# FINAL OUTPUT - FORMATTED FOR USE
# =============================================================================

print("\n" + "="*70)
print("FINAL 192 kHz SEPARATE BIQUAD COEFFICIENTS")
print("="*70)

print("""
┌─────────────────────────────────────────────────────────────────────┐
│  HIGH FREQUENCY (TREBLE) BIQUAD - APPLY FIRST                       │
└─────────────────────────────────────────────────────────────────────┘""")
print(f"poles = [{poles_192k_hf[0]:.10f}, {poles_192k_hf[1]:.10f}]")
print(f"zeros = [{zeros_192k_hf[0]:.10f}, {zeros_192k_hf[1]:.10f}]")
print(f"\na coefficients = [1.0, {a_hf[1]:.14f}, {a_hf[2]:.14f}]")
print(f"b coefficients = [1.0, {b_hf[1]:.14f}, {b_hf[2]:.14f}]")
print(f"\nGain at 1kHz = {gain_hf:.10f} dB")

print("""
┌─────────────────────────────────────────────────────────────────────┐
│  LOW FREQUENCY (BASS) BIQUAD - APPLY SECOND                         │
└─────────────────────────────────────────────────────────────────────┘""")
print(f"poles = [{poles_192k_lf[0]:.10f}, {poles_192k_lf[1]:.10f}]")
print(f"zeros = [{zeros_192k_lf[0]:.10f}, {zeros_192k_lf[1]:.10f}]")
print(f"\na coefficients = [1.0, {a_lf[1]:.14f}, {a_lf[2]:.14f}]")
print(f"b coefficients = [1.0, {b_lf[1]:.14f}, {b_lf[2]:.14f}]")
print(f"\nGain at 1kHz = {gain_lf:.10f} dB")

print("""
┌─────────────────────────────────────────────────────────────────────┐
│  USAGE NOTES                                                        │
└─────────────────────────────────────────────────────────────────────┘""")
print(f"Apply filters in order: HF first, then LF")
print(f"Combined gain at 1kHz = {gain_hf + gain_lf:.10f} dB")
print(f"Maximum combined error vs ideal RIAA = {max_error:.6f} dB")

plt.show()
