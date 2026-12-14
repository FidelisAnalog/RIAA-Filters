"""
Double-LF Turnover Biquad Optimizer

Generates a single biquad per sample rate that matches the RIAA LF shelf
with doubled turnover frequencies (for a record cut at half speed).

The standard RIAA LF shelf has:
  pole = 50.048724 Hz,  zero = 500.48724 Hz

On a record cut with the filter running at half speed, these sit at 2x:
  pole = 100.097448 Hz,  zero = 1000.97448 Hz

This is a first-order shelf, so only one pole/zero pair is needed for the
analog response. The second pair in the biquad handles bilinear transform
warping, same as the original RIAA LF optimizer.

Can be combined with:
  - Flat playback:  this filter alone
  - RIAA playback:  this filter + inverse HF biquad (swap a/b from standard)
"""

from scipy.optimize import brute, minimize
from numpy import *
import matplotlib.pyplot as plt

# Core functions (from riaa_biquad_optimizer.py)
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

def normalize_biquad_b(b, gain_dB):
    """Scale b coefficients to achieve 0dB gain at 1kHz"""
    scale = 10**(-gain_dB/20)
    return b * scale

# RIAA parameters
RIAA_POLE_1 = 50.048724
RIAA_ZERO_1 = 500.48724

# Doubled turnover frequencies (for a record cut at half speed)
DOUBLE_POLE = 2.0 * RIAA_POLE_1   # 100.097448
DOUBLE_ZERO = 2.0 * RIAA_ZERO_1   # 1000.97448


# =============================================================================
# OPTIMIZATION
# =============================================================================

def optimize_double_lf(fs, verbose=True):
    """
    Optimize a single biquad to match the doubled-turnover RIAA LF shelf.

    Target: first-order shelf with pole=100.097448, zero=1000.97448
    Method: same as original RIAA LF optimizer -- find 2-pole/2-zero biquad
    that best approximates the analog response via bilinear transform.
    """

    fs_khz = fs / 1000

    flog = linspace(log10(20), log10(20000), 400)
    f = 10.0 ** flog

    # Target: doubled-turnover LF shelf, normalized at 1 kHz
    target = dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], f))
    target = target - dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], 1000.))

    if verbose:
        print(f"\n{'='*70}")
        print(f"{fs_khz:.0f} kHz Double-LF Turnover Biquad Optimization")
        print(f"  Target: pole={DOUBLE_POLE:.6f} Hz, zero={DOUBLE_ZERO:.6f} Hz")
        print(f"{'='*70}")

    def error_func(x):
        pole1, pole2, zero1, zero2 = x
        Poles = [pole1, pole2]
        Zeros = [zero1, zero2]
        try:
            Hz = dB(Fz_at_f(Poles, Zeros, f, fs))
            Hz = Hz - dB(Fz_at_f(Poles, Zeros, 1000., fs))
            err = ptp(target - Hz)
            return err if isfinite(err) else 1e10
        except:
            return 1e10

    scale = fs / 96000.0

    if verbose:
        print("Phase 1: Grid search...")

    # Primary pole near 100 Hz, primary zero near 1001 Hz,
    # auxiliary pair near Nyquist (same pattern as original LF optimizer)
    step = 2000 * scale
    ranges = (
        slice(98, 103, 0.5),                       # pole1: near 100.097
        slice(65000*scale, 85000*scale, step),     # pole2: auxiliary HF
        slice(995, 1010, 1.5),                     # zero1: near 1000.97
        slice(65000*scale, 85000*scale, step),     # zero2: auxiliary HF
    )

    result_coarse = brute(error_func, ranges, finish=None)
    if verbose:
        print(f"  Grid search error: {error_func(result_coarse):.6f} dB")
        print("Phase 2: Local refinement...")

    result = minimize(error_func, result_coarse, method='Nelder-Mead',
                      options={'maxiter': 10000, 'xatol': 0.0001, 'fatol': 1e-10})

    poles = [result.x[0], result.x[1]]
    zeros = [result.x[2], result.x[3]]
    a, b, gain_dB = compute_biquad_coefficients(poles, zeros, fs)
    b_norm = normalize_biquad_b(array(b), gain_dB)

    if verbose:
        print(f"  Final error: {error_func(result.x):.8f} dB")
        print(f"\nResults:")
        print(f"  poles = [{poles[0]:.6f}, {poles[1]:.6f}]")
        print(f"  zeros = [{zeros[0]:.6f}, {zeros[1]:.6f}]")
        print(f"  Gain at 1kHz = {gain_dB:.4f} dB")

    # =========================================================================
    # VERIFICATION
    # =========================================================================

    f_test = 10.0 ** linspace(log10(20), log10(min(fs/4, 50000)), 500)

    # Ideal analog target
    target_test = dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], f_test))
    target_test = target_test - dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], 1000.))

    # Standard single RIAA LF (for reference)
    single_lf_test = dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], f_test))
    single_lf_test = single_lf_test - dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], 1000.))

    # Biquad response
    Hz_test = dB(Fz_at_f(poles, zeros, f_test, fs))
    Hz_test = Hz_test - dB(Fz_at_f(poles, zeros, 1000., fs))

    error_test = Hz_test - target_test
    max_error = max(abs(error_test))

    # Per-band errors
    mask_low = f_test <= 200
    mask_mid = (f_test > 200) & (f_test <= 5000)
    mask_high = f_test > 5000
    err_low = max(abs(error_test[mask_low])) if any(mask_low) else 0
    err_mid = max(abs(error_test[mask_mid])) if any(mask_mid) else 0
    err_high = max(abs(error_test[mask_high])) if any(mask_high) else 0

    # Spot-check
    f_spot = array([20., 50., 100., 200., 500., 800., 1000., 2000., 5000., 10000., 20000.])
    target_spot = dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], f_spot))
    target_spot = target_spot - dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], 1000.))
    single_spot = dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], f_spot))
    single_spot = single_spot - dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], 1000.))
    Hz_spot = dB(Fz_at_f(poles, zeros, f_spot, fs))
    Hz_spot = Hz_spot - dB(Fz_at_f(poles, zeros, 1000., fs))

    if verbose:
        print(f"\n  Validation ({len(f_test)} points, 20 Hz to {min(fs/4, 50000):.0f} Hz):")
        print(f"  Max error overall: {max_error:.6f} dB ({max_error*1000:.3f} mdB)")
        print(f"  Max error  <200 Hz: {err_low:.6f} dB")
        print(f"  Max error  200-5k:  {err_mid:.6f} dB")
        print(f"  Max error  >5 kHz:  {err_high:.6f} dB")
        print(f"\n  {'Freq':<8} {'Target':<11} {'Biquad':<11} {'Error':<11} {'Std RIAA':<11}")
        print("  " + "-" * 52)
        for i, freq in enumerate(f_spot):
            err = Hz_spot[i] - target_spot[i]
            print(f"  {freq:<8.0f} {target_spot[i]:+11.4f} {Hz_spot[i]:+11.4f} {err:+11.6f} {single_spot[i]:+11.4f}")

    return {
        'fs': fs,
        'poles': poles,
        'zeros': zeros,
        'a': list(a),
        'b': list(b),
        'b_norm': list(b_norm),
        'gain_dB': gain_dB,
        'max_error_dB': max_error,
        'error_by_band': {'low': err_low, 'mid': err_mid, 'high': err_high}
    }


# =============================================================================
# CLAMPED OPTIMIZATION (minimize LF boost, preserve 800 Hz+)
# =============================================================================

def optimize_double_lf_clamped(fs, verbose=True):
    """
    Optimize a single biquad to match the doubled-turnover RIAA LF shelf
    above 800 Hz while minimizing LF boost below 800 Hz.

    Uses the spare pole/zero pair (which the unclamped version parks near
    Nyquist) to roll off LF gain. Trades some in-band accuracy for
    significantly reduced subsonic boost.
    """

    fs_khz = fs / 1000

    flog = linspace(log10(20), log10(20000), 400)
    f = 10.0 ** flog

    # Target: doubled-turnover LF shelf, normalized at 1 kHz
    target = dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], f))
    target = target - dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], 1000.))

    mask_inband = f >= 800.
    mask_below = f < 800.

    if verbose:
        print(f"\n{'='*70}")
        print(f"{fs_khz:.0f} kHz Double-LF Turnover Biquad (CLAMPED) Optimization")
        print(f"  Target above 800 Hz: pole={DOUBLE_POLE:.6f}, zero={DOUBLE_ZERO:.6f}")
        print(f"  Below 800 Hz: minimize boost")
        print(f"{'='*70}")

    # LF ceiling: only penalize if peak LF gain exceeds this
    LF_CEILING = 10.0  # dB

    def error_func(x):
        pole1, pole2, zero1, zero2 = x
        Poles = [pole1, pole2]
        Zeros = [zero1, zero2]
        try:
            Hz = dB(Fz_at_f(Poles, Zeros, f, fs))
            Hz = Hz - dB(Fz_at_f(Poles, Zeros, 1000., fs))

            # In-band only: tight match to doubled-turnover target
            inband_err = ptp(Hz[mask_inband] - target[mask_inband])

            # Below 800 Hz: don't care about shape, just enforce ceiling
            lf_peak = max(Hz[mask_below])
            lf_penalty = max(0, lf_peak - LF_CEILING) ** 2

            cost = inband_err + 10.0 * lf_penalty
            return cost if isfinite(cost) else 1e10
        except:
            return 1e10

    scale = fs / 96000.0

    if verbose:
        print(f"  LF ceiling: {LF_CEILING} dB")
        print("Phase 1: Grid search...")

    # Let all four parameters float. Primary pole/zero near the shelf
    # frequencies, auxiliary pair anywhere from LF to HF.
    step = 3000 * scale
    ranges = (
        slice(90, 120, 3),                           # pole1: near 100
        slice(100, 2000, 100),                       # pole2: free to find LF rolloff
        slice(950, 1050, 10),                        # zero1: near 1001
        slice(100, 2000, 100),                       # zero2: free
    )

    result_coarse = brute(error_func, ranges, finish=None)
    if verbose:
        print(f"  Grid search cost: {error_func(result_coarse):.6f}")
        print("Phase 2: Local refinement...")

    result = minimize(error_func, result_coarse, method='Nelder-Mead',
                      options={'maxiter': 50000, 'xatol': 0.001, 'fatol': 1e-10})

    # Also try with auxiliary pair in HF range (may find different trade-off)
    if verbose:
        print("Phase 3: Trying HF auxiliary range...")

    ranges_hf = (
        slice(95, 108, 1),
        slice(5000, 50000*scale, 3000*scale),
        slice(995, 1010, 1.5),
        slice(5000, 50000*scale, 3000*scale),
    )
    r2_coarse = brute(error_func, ranges_hf, finish=None)
    r2 = minimize(error_func, r2_coarse, method='Nelder-Mead',
                  options={'maxiter': 50000, 'xatol': 0.001, 'fatol': 1e-10})

    # Also try with one zero at DC (explicit HPF character)
    if verbose:
        print("Phase 4: Trying with zero near DC...")

    ranges_dc = (
        slice(90, 120, 3),
        slice(100, 2000, 100),
        slice(950, 1050, 10),
        slice(0.01, 50, 5),                          # zero2: near DC
    )
    r3_coarse = brute(error_func, ranges_dc, finish=None)
    r3 = minimize(error_func, r3_coarse, method='Nelder-Mead',
                  options={'maxiter': 50000, 'xatol': 0.001, 'fatol': 1e-10})

    candidates = [
        ("LF-free", result),
        ("HF-aux", r2),
        ("DC-zero", r3),
    ]
    best_name, best_result = min(candidates, key=lambda c: error_func(c[1].x))

    if verbose:
        for name, res in candidates:
            print(f"  {name}: cost = {error_func(res.x):.6f}")
        print(f"  Winner: {best_name}")

    poles = [best_result.x[0], best_result.x[1]]
    zeros = [best_result.x[2], best_result.x[3]]
    a, b, gain_dB = compute_biquad_coefficients(poles, zeros, fs)
    b_norm = normalize_biquad_b(array(b), gain_dB)

    if verbose:
        print(f"\nResults ({best_name}):")
        print(f"  poles = [{poles[0]:.6f}, {poles[1]:.6f}]")
        print(f"  zeros = [{zeros[0]:.6f}, {zeros[1]:.6f}]")
        print(f"  Gain at 1kHz = {gain_dB:.4f} dB")

    # =========================================================================
    # VERIFICATION
    # =========================================================================

    f_test = 10.0 ** linspace(log10(20), log10(min(fs/4, 50000)), 500)

    target_test = dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], f_test))
    target_test = target_test - dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], 1000.))

    single_lf_test = dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], f_test))
    single_lf_test = single_lf_test - dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], 1000.))

    Hz_test = dB(Fz_at_f(poles, zeros, f_test, fs))
    Hz_test = Hz_test - dB(Fz_at_f(poles, zeros, 1000., fs))

    error_test = Hz_test - target_test

    # In-band error (800 Hz+)
    m_inband = f_test >= 800.
    err_inband = max(abs(error_test[m_inband])) if any(m_inband) else 0

    # Sub-band errors
    m_800_2k = (f_test >= 800) & (f_test <= 2000)
    m_2k_10k = (f_test > 2000) & (f_test <= 10000)
    m_10k_up = f_test > 10000
    err_800_2k = max(abs(error_test[m_800_2k])) if any(m_800_2k) else 0
    err_2k_10k = max(abs(error_test[m_2k_10k])) if any(m_2k_10k) else 0
    err_10k_up = max(abs(error_test[m_10k_up])) if any(m_10k_up) else 0

    # LF boost
    boost_20hz = Hz_test[0]
    m_low = f_test < 800.
    peak_lf = max(Hz_test[m_low]) if any(m_low) else 0

    # Spot-check
    f_spot = array([20., 50., 100., 200., 500., 800., 1000., 2000., 5000., 10000., 20000.])
    target_spot = dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], f_spot))
    target_spot = target_spot - dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], 1000.))
    single_spot = dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], f_spot))
    single_spot = single_spot - dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], 1000.))
    Hz_spot = dB(Fz_at_f(poles, zeros, f_spot, fs))
    Hz_spot = Hz_spot - dB(Fz_at_f(poles, zeros, 1000., fs))

    if verbose:
        print(f"\n  Validation ({len(f_test)} points, 20 Hz to {min(fs/4, 50000):.0f} Hz):")
        print(f"  In-band error (>=800 Hz): {err_inband:.6f} dB ({err_inband*1000:.3f} mdB)")
        print(f"    800-2k Hz:  {err_800_2k:.6f} dB")
        print(f"    2k-10k Hz:  {err_2k_10k:.6f} dB")
        print(f"    >10k Hz:    {err_10k_up:.6f} dB")
        print(f"  Peak LF boost (<800 Hz): {peak_lf:.2f} dB")
        print(f"  Boost at 20 Hz: {boost_20hz:.2f} dB")
        print(f"\n  {'Freq':<8} {'Target':<11} {'Biquad':<11} {'Error':<11} {'Std RIAA':<11}")
        print("  " + "-" * 52)
        for i, freq in enumerate(f_spot):
            err = Hz_spot[i] - target_spot[i]
            print(f"  {freq:<8.0f} {target_spot[i]:+11.4f} {Hz_spot[i]:+11.4f} {err:+11.6f} {single_spot[i]:+11.4f}")

    return {
        'fs': fs,
        'strategy': best_name,
        'poles': poles,
        'zeros': zeros,
        'a': list(a),
        'b': list(b),
        'b_norm': list(b_norm),
        'gain_dB': gain_dB,
        'max_inband_error_dB': err_inband,
        'peak_lf_boost_dB': peak_lf,
        'boost_20hz_dB': boost_20hz,
        'error_by_band': {
            '800-2k': err_800_2k,
            '2k-10k': err_2k_10k,
            '10k+': err_10k_up
        }
    }


# =============================================================================
# OUTPUT FORMATTING
# =============================================================================

def print_coefficients(results):
    print(f"\n{'#'*74}")
    print(f"#  DOUBLE-LF TURNOVER BIQUAD COEFFICIENTS")
    print(f"#  Target: pole={DOUBLE_POLE:.6f} Hz, zero={DOUBLE_ZERO:.6f} Hz")
    print(f"{'#'*74}")

    for r in results:
        fs_khz = r['fs'] / 1000
        print(f"""
+-------------------------------------------------------------------------+
|  {fs_khz:>3.0f} kHz DOUBLE-LF TURNOVER BIQUAD                                  |
+-------------------------------------------------------------------------+""")
        print(f"poles = [{r['poles'][0]:.10f}, {r['poles'][1]:.10f}]")
        print(f"zeros = [{r['zeros'][0]:.10f}, {r['zeros'][1]:.10f}]")
        print(f"\n  Native (gain = {r['gain_dB']:.4f} dB at 1kHz):")
        print(f"    a = [1.0, {r['a'][1]:.14f}, {r['a'][2]:.14f}]")
        print(f"    b = [1.0, {r['b'][1]:.14f}, {r['b'][2]:.14f}]")
        print(f"\n  Normalized (0 dB at 1kHz):")
        print(f"    a = [1.0, {r['a'][1]:.14f}, {r['a'][2]:.14f}]")
        print(f"    b = [{r['b_norm'][0]:.14f}, {r['b_norm'][1]:.14f}, {r['b_norm'][2]:.14f}]")
        print(f"\n  Max error: {r['max_error_dB']:.6f} dB ({r['max_error_dB']*1e6:.1f} udB)")
        print(f"\n  Audacity Nyquist Prompt:")
        print(f"    (biquad-m *track* {r['b_norm'][0]:.14f} {r['b_norm'][1]:.14f} {r['b_norm'][2]:.14f} 1.0 {r['a'][1]:.14f} {r['a'][2]:.14f})")


def print_clamped_coefficients(results):
    print(f"\n{'#'*74}")
    print(f"#  DOUBLE-LF TURNOVER BIQUAD COEFFICIENTS (CLAMPED - minimized LF boost)")
    print(f"#  Target above 800 Hz: pole={DOUBLE_POLE:.6f} Hz, zero={DOUBLE_ZERO:.6f} Hz")
    print(f"{'#'*74}")

    for r in results:
        fs_khz = r['fs'] / 1000
        print(f"""
+-------------------------------------------------------------------------+
|  {fs_khz:>3.0f} kHz DOUBLE-LF TURNOVER BIQUAD (CLAMPED, {r['strategy']})
+-------------------------------------------------------------------------+""")
        print(f"poles = [{r['poles'][0]:.10f}, {r['poles'][1]:.10f}]")
        print(f"zeros = [{r['zeros'][0]:.10f}, {r['zeros'][1]:.10f}]")
        print(f"\n  Native (gain = {r['gain_dB']:.4f} dB at 1kHz):")
        print(f"    a = [1.0, {r['a'][1]:.14f}, {r['a'][2]:.14f}]")
        print(f"    b = [1.0, {r['b'][1]:.14f}, {r['b'][2]:.14f}]")
        print(f"\n  Normalized (0 dB at 1kHz):")
        print(f"    a = [1.0, {r['a'][1]:.14f}, {r['a'][2]:.14f}]")
        print(f"    b = [{r['b_norm'][0]:.14f}, {r['b_norm'][1]:.14f}, {r['b_norm'][2]:.14f}]")
        print(f"\n  In-band error (>=800 Hz): {r['max_inband_error_dB']:.6f} dB ({r['max_inband_error_dB']*1000:.3f} mdB)")
        print(f"  Peak LF boost (<800 Hz):  {r['peak_lf_boost_dB']:.2f} dB")
        print(f"  Boost at 20 Hz:           {r['boost_20hz_dB']:.2f} dB")
        print(f"\n  Audacity Nyquist Prompt:")
        print(f"    (biquad-m *track* {r['b_norm'][0]:.14f} {r['b_norm'][1]:.14f} {r['b_norm'][2]:.14f} 1.0 {r['a'][1]:.14f} {r['a'][2]:.14f})")


# =============================================================================
# PLOTS
# =============================================================================

def create_plots(results):
    max_freq = 50000.
    f_plot = 10.0 ** linspace(log10(20), log10(max_freq), 500)

    # Target: doubled-turnover shelf
    target_plot = dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], f_plot))
    target_plot = target_plot - dB(Fs_at_f([DOUBLE_POLE], [DOUBLE_ZERO], 1000.))

    # Standard single RIAA LF (for comparison)
    single_plot = dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], f_plot))
    single_plot = single_plot - dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], 1000.))

    colors = ['blue', 'green', 'red', 'purple']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Double-LF Turnover Biquads (pole={DOUBLE_POLE:.2f}, zero={DOUBLE_ZERO:.2f})', fontsize=14)

    # Full response
    ax = axes[0, 0]
    ax.semilogx(f_plot, target_plot, 'k--', label='Double-LF target', linewidth=2)
    ax.semilogx(f_plot, single_plot, 'gray', label='Standard RIAA LF', linewidth=1, alpha=0.5)
    for i, r in enumerate(results):
        fs = r['fs']
        Hz = dB(Fz_at_f(r['poles'], r['zeros'], f_plot, fs))
        Hz = Hz - dB(Fz_at_f(r['poles'], r['zeros'], 1000., fs))
        ax.semilogx(f_plot, Hz, color=colors[i], label=f'{fs/1000:.0f} kHz', linewidth=1.5, alpha=0.8)
    ax.set_title('Biquad Response vs Ideal')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.legend(fontsize=8)
    ax.grid(True, which='both')
    ax.set_xlim([20, max_freq])

    # Error
    ax = axes[0, 1]
    for i, r in enumerate(results):
        fs = r['fs']
        Hz = dB(Fz_at_f(r['poles'], r['zeros'], f_plot, fs))
        Hz = Hz - dB(Fz_at_f(r['poles'], r['zeros'], 1000., fs))
        error = Hz - target_plot
        ax.semilogx(f_plot, error, color=colors[i],
                    label=f'{fs/1000:.0f} kHz (max: {r["max_error_dB"]*1000:.2f} mdB)',
                    linewidth=1.5)
    ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    ax.axhline(y=0.005, color='gray', linestyle=':', linewidth=1, label='+/-5 mdB')
    ax.axhline(y=-0.005, color='gray', linestyle=':', linewidth=1)
    ax.set_title('Error vs Ideal Double-LF')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Error (dB)')
    ax.legend(fontsize=8)
    ax.grid(True, which='both')
    ax.set_xlim([20, max_freq])

    # LF detail
    ax = axes[1, 0]
    f_low = f_plot[f_plot < 2000.]
    ax.semilogx(f_low, target_plot[f_plot < 2000.], 'k--', label='Double-LF target', linewidth=2)
    ax.semilogx(f_low, single_plot[f_plot < 2000.], 'gray', label='Standard RIAA LF', linewidth=1, alpha=0.5)
    for i, r in enumerate(results):
        fs = r['fs']
        Hz = dB(Fz_at_f(r['poles'], r['zeros'], f_low, fs))
        Hz = Hz - dB(Fz_at_f(r['poles'], r['zeros'], 1000., fs))
        ax.semilogx(f_low, Hz, color=colors[i], label=f'{fs/1000:.0f} kHz', linewidth=1.5, alpha=0.8)
    ax.set_title('LF Detail')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.legend(fontsize=8)
    ax.grid(True, which='both')
    ax.set_xlim([20, 2000])

    # HF detail
    ax = axes[1, 1]
    f_high = f_plot[f_plot >= 500.]
    ax.semilogx(f_high, target_plot[f_plot >= 500.], 'k--', label='Double-LF target', linewidth=2)
    for i, r in enumerate(results):
        fs = r['fs']
        Hz = dB(Fz_at_f(r['poles'], r['zeros'], f_high, fs))
        Hz = Hz - dB(Fz_at_f(r['poles'], r['zeros'], 1000., fs))
        ax.semilogx(f_high, Hz, color=colors[i], label=f'{fs/1000:.0f} kHz', linewidth=1.5, alpha=0.8)
    ax.set_title('HF Detail (500 Hz+)')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.legend(fontsize=8)
    ax.grid(True, which='both')
    ax.set_xlim([500, max_freq])

    plt.tight_layout()
    plt.savefig('double_lf_clamped.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved: double_lf_clamped.png")
    return fig


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':

    sample_rates = [96000., 192000., 384000.]

    # =========================================================================
    # UNCLAMPED (exact match, aux pair near Nyquist)
    # =========================================================================

    print("="*74)
    print("  DOUBLE-LF TURNOVER BIQUAD OPTIMIZER (UNCLAMPED)")
    print(f"  Target: pole={DOUBLE_POLE:.6f} Hz, zero={DOUBLE_ZERO:.6f} Hz")
    print("="*74)

    results_exact = []
    for fs in sample_rates:
        r = optimize_double_lf(fs, verbose=True)
        results_exact.append(r)

    print_coefficients(results_exact)

    # =========================================================================
    # CLAMPED (minimize LF boost, preserve 800 Hz+)
    # =========================================================================

    print("\n\n")
    print("="*74)
    print("  DOUBLE-LF TURNOVER BIQUAD OPTIMIZER (CLAMPED)")
    print(f"  Target above 800 Hz: pole={DOUBLE_POLE:.6f} Hz, zero={DOUBLE_ZERO:.6f} Hz")
    print(f"  Below 800 Hz: minimize boost")
    print("="*74)

    results_clamped = []
    for fs in sample_rates:
        r = optimize_double_lf_clamped(fs, verbose=True)
        results_clamped.append(r)

    print_clamped_coefficients(results_clamped)

    # =========================================================================
    # COMPARISON
    # =========================================================================

    print(f"\n\n{'='*74}")
    print("COMPARISON: UNCLAMPED vs CLAMPED")
    print(f"{'='*74}")
    print(f"\n{'Rate':<8} {'--- UNCLAMPED ---':<30} {'--- CLAMPED ---':<40}")
    print(f"{'':8} {'Error(udB)':<12} {'20Hz boost':<12} {'Inband(mdB)':<14} {'20Hz boost':<12} {'Peak LF':<10}")
    print("-" * 80)
    for re, rc in zip(results_exact, results_clamped):
        fs_khz = re['fs'] / 1000
        # unclamped 20Hz boost
        f20 = array([20.])
        hz20_e = dB(Fz_at_f(re['poles'], re['zeros'], f20, re['fs']))
        hz20_e = hz20_e - dB(Fz_at_f(re['poles'], re['zeros'], 1000., re['fs']))
        print(f"{fs_khz:>4.0f}k   {re['max_error_dB']*1e6:<12.1f} {float(hz20_e):+12.1f} {rc['max_inband_error_dB']*1000:<14.3f} {rc['boost_20hz_dB']:+12.1f} {rc['peak_lf_boost_dB']:+10.1f}")

    fig = create_plots(results_exact)

    print(f"""
+-------------------------------------------------------------------------+
|  USAGE                                                                  |
+-------------------------------------------------------------------------+
  UNCLAMPED: exact doubled-turnover shelf, ~17 dB boost at 20 Hz
  CLAMPED:   same correction above 800 Hz, reduced LF boost

  Flat playback:  apply chosen biquad alone
  RIAA playback:  apply chosen biquad + inverse HF biquad (swap a<->b)
""")

    plt.show()
