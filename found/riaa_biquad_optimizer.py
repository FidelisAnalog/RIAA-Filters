"""
RIAA Biquad Optimizer - Complete Multi-Sample-Rate Version
Generates SINGLE and DUAL (bass/treble) biquads for 96, 192, 384, 768 kHz
Outputs both native gain and 0dB-normalized coefficients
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

def normalize_biquad_b(b, gain_dB):
    """Scale b coefficients to achieve 0dB gain at 1kHz"""
    scale = 10**(-gain_dB/20)
    return b * scale

# RIAA parameters
RIAA_POLE_1 = 50.048724      
RIAA_POLE_2 = 2122.0659      
RIAA_ZERO_1 = 500.48724      
RIAA_POLES = [RIAA_POLE_1, RIAA_POLE_2]
RIAA_ZEROS = [RIAA_ZERO_1, inf]

# =============================================================================
# SINGLE BIQUAD OPTIMIZATION
# =============================================================================

def optimize_single_biquad(fs, verbose=True):
    """
    Optimize a single biquad to approximate full RIAA response.
    Returns dict with coefficients (native and normalized).
    """
    
    fs_khz = fs / 1000
    
    # Frequency array for optimization
    flog = linspace(log10(20), log10(20000), 400)
    f = 10.0 ** flog
    
    # Target: full RIAA response normalized to 0dB at 1kHz
    target = dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, f))
    target = target - dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, 1000.))
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"{fs_khz:.0f} kHz SINGLE BIQUAD Optimization")
        print(f"{'='*70}")
    
    def single_error(x):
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
    
    # Scale search based on sample rate
    scale = fs / 96000.0
    
    if verbose:
        print("Phase 1: Grid search...")
    
    # Search around RIAA poles/zeros, with auxiliary high-freq pole/zero
    step_single = 3000 * scale
    ranges = (
        slice(48, 55, 1),                        # pole1: around 50 Hz
        slice(2000, 2300, 20),                   # pole2: around 2122 Hz
        slice(480, 520, 5),                      # zero1: around 500 Hz
        slice(20000*scale, 50000*scale, step_single)  # zero2: auxiliary HF zero
    )
    
    result_coarse = brute(single_error, ranges, finish=None)
    if verbose:
        print(f"  Grid search error: {single_error(result_coarse):.6f} dB")
        print("Phase 2: Local refinement...")
    
    result = minimize(single_error, result_coarse, method='Nelder-Mead',
                      options={'maxiter': 10000, 'xatol': 0.001, 'fatol': 1e-9})
    
    poles = [result.x[0], result.x[1]]
    zeros = [result.x[2], result.x[3]]
    a, b, gain_dB = compute_biquad_coefficients(poles, zeros, fs)
    
    if verbose:
        print(f"  Final error: {single_error(result.x):.6f} dB")
        print(f"\nSingle Biquad Results:")
        print(f"  poles = [{poles[0]:.4f}, {poles[1]:.4f}]")
        print(f"  zeros = [{zeros[0]:.4f}, {zeros[1]:.4f}]")
        print(f"  Gain at 1kHz = {gain_dB:.4f} dB")
    
    # Normalized coefficients
    b_norm = normalize_biquad_b(array(b), gain_dB)
    
    # Verification
    f_test = array([20., 50., 100., 200., 500., 1000., 2000., 5000., 10000., 15000., 20000.])
    Hs_ideal = dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, f_test))
    Hs_ideal = Hs_ideal - dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, 1000.))
    Hz = dB(Fz_at_f(poles, zeros, f_test, fs))
    Hz = Hz - dB(Fz_at_f(poles, zeros, 1000., fs))
    max_error = max(abs(Hz - Hs_ideal))
    
    if verbose:
        print(f"\n  Maximum error vs ideal RIAA: {max_error:.6f} dB")
    
    return {
        'fs': fs,
        'poles': poles,
        'zeros': zeros,
        'a': list(a),
        'b': list(b),
        'b_norm': list(b_norm),
        'gain_dB': gain_dB,
        'max_error_dB': max_error
    }


# =============================================================================
# DUAL BIQUAD OPTIMIZATION (Separate Bass/Treble)
# =============================================================================

def optimize_dual_biquads(fs, verbose=True):
    """
    Optimize separate HF and LF RIAA biquads for given sample rate.
    Returns dict with all coefficients (native and normalized).
    """
    
    fs_khz = fs / 1000
    
    # Frequency array for optimization
    flog = linspace(log10(20), log10(20000), 400)
    f = 10.0 ** flog
    
    # Target responses
    target_hf = dB(Fs_at_f([RIAA_POLE_2], [inf], f))
    target_hf = target_hf - dB(Fs_at_f([RIAA_POLE_2], [inf], 1000.))
    
    target_lf = dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], f))
    target_lf = target_lf - dB(Fs_at_f([RIAA_POLE_1], [RIAA_ZERO_1], 1000.))
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"{fs_khz:.0f} kHz DUAL BIQUAD Optimization")
        print(f"{'='*70}")
    
    # =========================================================================
    # HIGH FREQUENCY OPTIMIZATION
    # =========================================================================
    
    if verbose:
        print(f"\n--- HIGH FREQUENCY (Treble) Biquad ---\n")
    
    def hf_error(x):
        pole1, pole2, zero1, zero2 = x
        Poles = [pole1, pole2]
        Zeros = [zero1, zero2]
        try:
            Hz = dB(Fz_at_f(Poles, Zeros, f, fs))
            Hz = Hz - dB(Fz_at_f(Poles, Zeros, 1000., fs))
            err = ptp(target_hf - Hz)
            return err if isfinite(err) else 1e10
        except:
            return 1e10
    
    scale = fs / 96000.0
    
    if verbose:
        print("Phase 1: Grid search...")
    
    step = 2000 * scale  # Scale step size too
    ranges_hf = (
        slice(2100, 2150, 5),                    # pole1: around 2122 (RIAA)
        slice(30000*scale, 50000*scale, step),   # pole2: scales with fs
        slice(25000*scale, 45000*scale, step),   # zero1: scales with fs
        slice(40000*scale, 70000*scale, step*1.5)# zero2: scales with fs
    )
    
    result_hf_coarse = brute(hf_error, ranges_hf, finish=None)
    if verbose:
        print(f"  Grid search error: {hf_error(result_hf_coarse):.6f} dB")
        print("Phase 2: Local refinement...")
    
    result_hf = minimize(hf_error, result_hf_coarse, method='Nelder-Mead',
                         options={'maxiter': 10000, 'xatol': 0.01, 'fatol': 1e-9})
    
    poles_hf = [result_hf.x[0], result_hf.x[1]]
    zeros_hf = [result_hf.x[2], result_hf.x[3]]
    a_hf, b_hf, gain_hf = compute_biquad_coefficients(poles_hf, zeros_hf, fs)
    
    if verbose:
        print(f"  Final error: {hf_error(result_hf.x):.8f} dB")
        print(f"\nHF Results:")
        print(f"  poles = [{poles_hf[0]:.4f}, {poles_hf[1]:.4f}]")
        print(f"  zeros = [{zeros_hf[0]:.4f}, {zeros_hf[1]:.4f}]")
        print(f"  Gain at 1kHz = {gain_hf:.4f} dB")
    
    # =========================================================================
    # LOW FREQUENCY OPTIMIZATION
    # =========================================================================
    
    if verbose:
        print(f"\n--- LOW FREQUENCY (Bass) Biquad ---\n")
    
    def lf_error(x):
        pole1, pole2, zero1, zero2 = x
        Poles = [pole1, pole2]
        Zeros = [zero1, zero2]
        try:
            Hz = dB(Fz_at_f(Poles, Zeros, f, fs))
            Hz = Hz - dB(Fz_at_f(Poles, Zeros, 1000., fs))
            err = ptp(target_lf - Hz)
            return err if isfinite(err) else 1e10
        except:
            return 1e10
    
    if verbose:
        print("Phase 1: Grid search...")
    
    step_lf = 2000 * scale
    ranges_lf = (
        slice(49.5, 51.0, 0.15),                   # pole1: around 50.05 (RIAA)
        slice(65000*scale, 85000*scale, step_lf),  # pole2: scales with fs
        slice(499.5, 502.0, 0.25),                 # zero1: around 500.5 (RIAA)
        slice(65000*scale, 85000*scale, step_lf)   # zero2: scales with fs
    )
    
    result_lf_coarse = brute(lf_error, ranges_lf, finish=None)
    if verbose:
        print(f"  Grid search error: {lf_error(result_lf_coarse):.6f} dB")
        print("Phase 2: Local refinement...")
    
    result_lf = minimize(lf_error, result_lf_coarse, method='Nelder-Mead',
                         options={'maxiter': 10000, 'xatol': 0.0001, 'fatol': 1e-10})
    
    poles_lf = [result_lf.x[0], result_lf.x[1]]
    zeros_lf = [result_lf.x[2], result_lf.x[3]]
    a_lf, b_lf, gain_lf = compute_biquad_coefficients(poles_lf, zeros_lf, fs)
    
    if verbose:
        print(f"  Final error: {lf_error(result_lf.x):.8f} dB")
        print(f"\nLF Results:")
        print(f"  poles = [{poles_lf[0]:.4f}, {poles_lf[1]:.4f}]")
        print(f"  zeros = [{zeros_lf[0]:.4f}, {zeros_lf[1]:.4f}]")
        print(f"  Gain at 1kHz = {gain_lf:.4f} dB")
    
    # =========================================================================
    # COMPUTE NORMALIZED COEFFICIENTS
    # =========================================================================
    
    b_hf_norm = normalize_biquad_b(array(b_hf), gain_hf)
    b_lf_norm = normalize_biquad_b(array(b_lf), gain_lf)
    
    # =========================================================================
    # VERIFICATION
    # =========================================================================
    
    f_test = array([20., 50., 100., 200., 500., 1000., 2000., 5000., 10000., 15000., 20000.])
    
    # Ideal RIAA
    Hs_ideal = dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, f_test))
    Hs_ideal = Hs_ideal - dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, 1000.))
    
    # Combined biquads
    Hz_hf = dB(Fz_at_f(poles_hf, zeros_hf, f_test, fs))
    Hz_hf = Hz_hf - dB(Fz_at_f(poles_hf, zeros_hf, 1000., fs))
    Hz_lf = dB(Fz_at_f(poles_lf, zeros_lf, f_test, fs))
    Hz_lf = Hz_lf - dB(Fz_at_f(poles_lf, zeros_lf, 1000., fs))
    Hz_combined = Hz_hf + Hz_lf
    
    max_error = max(abs(Hz_combined - Hs_ideal))
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Combined Response Verification")
        print(f"{'='*70}")
        print(f"\n{'Freq (Hz)':<10} {'Ideal (dB)':<12} {f'{fs_khz:.0f}k (dB)':<12} {'Error (dB)':<12}")
        print("-" * 46)
        for i, freq in enumerate(f_test):
            error = Hz_combined[i] - Hs_ideal[i]
            print(f"{freq:<10.0f} {Hs_ideal[i]:<+12.4f} {Hz_combined[i]:<+12.4f} {error:<+12.6f}")
        print(f"\nMaximum absolute error: {max_error:.6f} dB")
    
    return {
        'fs': fs,
        'hf': {
            'poles': poles_hf,
            'zeros': zeros_hf,
            'a': list(a_hf),
            'b': list(b_hf),
            'b_norm': list(b_hf_norm),
            'gain_dB': gain_hf
        },
        'lf': {
            'poles': poles_lf,
            'zeros': zeros_lf,
            'a': list(a_lf),
            'b': list(b_lf),
            'b_norm': list(b_lf_norm),
            'gain_dB': gain_lf
        },
        'combined_gain_dB': gain_hf + gain_lf,
        'max_error_dB': max_error
    }


# =============================================================================
# OUTPUT FORMATTING
# =============================================================================

def print_single_coefficients(results):
    """Print formatted coefficient tables for single biquads"""
    
    print(f"\n{'#'*74}")
    print(f"#  SINGLE BIQUAD COEFFICIENTS (All Sample Rates)")
    print(f"{'#'*74}")
    
    for r in results:
        fs_khz = r['fs'] / 1000
        print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  {fs_khz:>3.0f} kHz SINGLE BIQUAD                                                │
└─────────────────────────────────────────────────────────────────────────┘""")
        print(f"poles = [{r['poles'][0]:.10f}, {r['poles'][1]:.10f}]")
        print(f"zeros = [{r['zeros'][0]:.10f}, {r['zeros'][1]:.10f}]")
        print(f"\n  Native (gain = {r['gain_dB']:.4f} dB at 1kHz):")
        print(f"    a = [1.0, {r['a'][1]:.14f}, {r['a'][2]:.14f}]")
        print(f"    b = [1.0, {r['b'][1]:.14f}, {r['b'][2]:.14f}]")
        print(f"\n  Normalized (0 dB at 1kHz):")
        print(f"    a = [1.0, {r['a'][1]:.14f}, {r['a'][2]:.14f}]")
        print(f"    b = [{r['b_norm'][0]:.14f}, {r['b_norm'][1]:.14f}, {r['b_norm'][2]:.14f}]")
        print(f"\n  Max error: {r['max_error_dB']:.6f} dB ({r['max_error_dB']*1e6:.1f} µdB)")


def print_dual_coefficients(results):
    """Print formatted coefficient tables for dual biquads"""
    
    for r in results:
        fs_khz = r['fs'] / 1000
        print(f"\n{'#'*74}")
        print(f"#  {fs_khz:.0f} kHz DUAL BIQUAD COEFFICIENTS (Separate Bass/Treble)")
        print(f"{'#'*74}")
        
        print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  HIGH FREQUENCY (TREBLE) BIQUAD - APPLY FIRST                           │
└─────────────────────────────────────────────────────────────────────────┘""")
        print(f"poles = [{r['hf']['poles'][0]:.10f}, {r['hf']['poles'][1]:.10f}]")
        print(f"zeros = [{r['hf']['zeros'][0]:.10f}, {r['hf']['zeros'][1]:.10f}]")
        print(f"\n  Native (gain = {r['hf']['gain_dB']:.4f} dB at 1kHz):")
        print(f"    a = [1.0, {r['hf']['a'][1]:.14f}, {r['hf']['a'][2]:.14f}]")
        print(f"    b = [1.0, {r['hf']['b'][1]:.14f}, {r['hf']['b'][2]:.14f}]")
        print(f"\n  Normalized (0 dB at 1kHz):")
        print(f"    a = [1.0, {r['hf']['a'][1]:.14f}, {r['hf']['a'][2]:.14f}]")
        print(f"    b = [{r['hf']['b_norm'][0]:.14f}, {r['hf']['b_norm'][1]:.14f}, {r['hf']['b_norm'][2]:.14f}]")
        
        print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  LOW FREQUENCY (BASS) BIQUAD - APPLY SECOND                             │
└─────────────────────────────────────────────────────────────────────────┘""")
        print(f"poles = [{r['lf']['poles'][0]:.10f}, {r['lf']['poles'][1]:.10f}]")
        print(f"zeros = [{r['lf']['zeros'][0]:.10f}, {r['lf']['zeros'][1]:.10f}]")
        print(f"\n  Native (gain = {r['lf']['gain_dB']:.4f} dB at 1kHz):")
        print(f"    a = [1.0, {r['lf']['a'][1]:.14f}, {r['lf']['a'][2]:.14f}]")
        print(f"    b = [1.0, {r['lf']['b'][1]:.14f}, {r['lf']['b'][2]:.14f}]")
        print(f"\n  Normalized (0 dB at 1kHz):")
        print(f"    a = [1.0, {r['lf']['a'][1]:.14f}, {r['lf']['a'][2]:.14f}]")
        print(f"    b = [{r['lf']['b_norm'][0]:.14f}, {r['lf']['b_norm'][1]:.14f}, {r['lf']['b_norm'][2]:.14f}]")
        
        print(f"""
┌─────────────────────────────────────────────────────────────────────────┐
│  SUMMARY                                                                │
└─────────────────────────────────────────────────────────────────────────┘""")
        print(f"  Combined native gain at 1kHz: {r['combined_gain_dB']:.4f} dB")
        print(f"  Maximum error vs ideal RIAA:  {r['max_error_dB']:.6f} dB ({r['max_error_dB']*1e6:.1f} µdB)")


def create_plots(single_results, dual_results):
    """Create comparison plots"""
    
    f_plot = 10.0 ** linspace(log10(20), log10(20000), 500)
    
    # Ideal RIAA
    Hs_ideal = dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, f_plot))
    Hs_ideal = Hs_ideal - dB(Fs_at_f(RIAA_POLES, RIAA_ZEROS, 1000.))
    
    colors = ['blue', 'green', 'red', 'purple']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('RIAA Biquads - Single vs Dual, All Sample Rates', fontsize=14)
    
    # Single biquad responses
    ax = axes[0, 0]
    ax.semilogx(f_plot, Hs_ideal, 'k--', label='Ideal RIAA', linewidth=2)
    for i, r in enumerate(single_results):
        fs = r['fs']
        fs_khz = fs / 1000
        Hz = dB(Fz_at_f(r['poles'], r['zeros'], f_plot, fs))
        Hz = Hz - dB(Fz_at_f(r['poles'], r['zeros'], 1000., fs))
        ax.semilogx(f_plot, Hz, color=colors[i], label=f'{fs_khz:.0f} kHz', linewidth=1.5, alpha=0.8)
    ax.set_title('Single Biquad Response vs Ideal RIAA')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.legend()
    ax.grid(True, which='both')
    ax.set_xlim([20, 20000])
    
    # Single biquad error
    ax = axes[0, 1]
    for i, r in enumerate(single_results):
        fs = r['fs']
        fs_khz = fs / 1000
        Hz = dB(Fz_at_f(r['poles'], r['zeros'], f_plot, fs))
        Hz = Hz - dB(Fz_at_f(r['poles'], r['zeros'], 1000., fs))
        error = Hz - Hs_ideal
        ax.semilogx(f_plot, error, color=colors[i], 
                    label=f'{fs_khz:.0f} kHz (max: {r["max_error_dB"]*1000:.2f} mdB)', linewidth=1.5)
    ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    ax.axhline(y=0.1, color='gray', linestyle=':', linewidth=1, label='±0.1 dB')
    ax.axhline(y=-0.1, color='gray', linestyle=':', linewidth=1)
    ax.set_title('Single Biquad Error vs Ideal RIAA')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Error (dB)')
    ax.legend(fontsize=8)
    ax.grid(True, which='both')
    ax.set_xlim([20, 20000])
    
    # Dual biquad responses
    ax = axes[1, 0]
    ax.semilogx(f_plot, Hs_ideal, 'k--', label='Ideal RIAA', linewidth=2)
    for i, r in enumerate(dual_results):
        fs = r['fs']
        fs_khz = fs / 1000
        Hz_hf = dB(Fz_at_f(r['hf']['poles'], r['hf']['zeros'], f_plot, fs))
        Hz_hf = Hz_hf - dB(Fz_at_f(r['hf']['poles'], r['hf']['zeros'], 1000., fs))
        Hz_lf = dB(Fz_at_f(r['lf']['poles'], r['lf']['zeros'], f_plot, fs))
        Hz_lf = Hz_lf - dB(Fz_at_f(r['lf']['poles'], r['lf']['zeros'], 1000., fs))
        Hz_combined = Hz_hf + Hz_lf
        ax.semilogx(f_plot, Hz_combined, color=colors[i], label=f'{fs_khz:.0f} kHz', linewidth=1.5, alpha=0.8)
    ax.set_title('Dual Biquad Combined Response vs Ideal RIAA')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Magnitude (dB)')
    ax.legend()
    ax.grid(True, which='both')
    ax.set_xlim([20, 20000])
    
    # Dual biquad error
    ax = axes[1, 1]
    for i, r in enumerate(dual_results):
        fs = r['fs']
        fs_khz = fs / 1000
        Hz_hf = dB(Fz_at_f(r['hf']['poles'], r['hf']['zeros'], f_plot, fs))
        Hz_hf = Hz_hf - dB(Fz_at_f(r['hf']['poles'], r['hf']['zeros'], 1000., fs))
        Hz_lf = dB(Fz_at_f(r['lf']['poles'], r['lf']['zeros'], f_plot, fs))
        Hz_lf = Hz_lf - dB(Fz_at_f(r['lf']['poles'], r['lf']['zeros'], 1000., fs))
        Hz_combined = Hz_hf + Hz_lf
        error = Hz_combined - Hs_ideal
        ax.semilogx(f_plot, error, color=colors[i], 
                    label=f'{fs_khz:.0f} kHz (max: {r["max_error_dB"]*1e6:.1f} µdB)', linewidth=1.5)
    ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    ax.axhline(y=0.005, color='gray', linestyle=':', linewidth=1, label='±0.005 dB')
    ax.axhline(y=-0.005, color='gray', linestyle=':', linewidth=1)
    ax.set_title('Dual Biquad Error vs Ideal RIAA')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Error (dB)')
    ax.legend(fontsize=8)
    ax.grid(True, which='both')
    ax.set_xlim([20, 20000])
    
    plt.tight_layout()
    plt.savefig('riaa_all_biquads.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved: riaa_all_biquads.png")
    
    return fig


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    
    sample_rates = [96000., 192000., 384000., 768000.]
    
    print("="*74)
    print("  RIAA BIQUAD OPTIMIZER")
    print("  Single and Dual biquads for 96, 192, 384, 768 kHz")
    print("="*74)
    
    # Optimize single biquads
    print("\n" + "="*74)
    print("  SINGLE BIQUAD OPTIMIZATION")
    print("="*74)
    
    single_results = []
    for fs in sample_rates:
        r = optimize_single_biquad(fs, verbose=True)
        single_results.append(r)
    
    # Optimize dual biquads
    print("\n" + "="*74)
    print("  DUAL BIQUAD OPTIMIZATION")
    print("="*74)
    
    dual_results = []
    for fs in sample_rates:
        r = optimize_dual_biquads(fs, verbose=True)
        dual_results.append(r)
    
    # Print all coefficients
    print_single_coefficients(single_results)
    print_dual_coefficients(dual_results)
    
    # Create plots
    fig = create_plots(single_results, dual_results)
    
    # Summary tables
    print(f"\n{'='*74}")
    print("SUMMARY - SINGLE BIQUADS")
    print(f"{'='*74}")
    print(f"\n{'Sample Rate':<12} {'Max Error (dB)':<16} {'Max Error (mdB)':<16} {'Gain at 1kHz':<14}")
    print("-" * 58)
    for r in single_results:
        fs_khz = r['fs'] / 1000
        print(f"{fs_khz:>6.0f} kHz    {r['max_error_dB']:<16.6f} {r['max_error_dB']*1000:<16.3f} {r['gain_dB']:<+14.4f}")
    
    print(f"\n{'='*74}")
    print("SUMMARY - DUAL BIQUADS")
    print(f"{'='*74}")
    print(f"\n{'Sample Rate':<12} {'Max Error (dB)':<16} {'Max Error (µdB)':<16} {'Combined Gain':<14}")
    print("-" * 58)
    for r in dual_results:
        fs_khz = r['fs'] / 1000
        print(f"{fs_khz:>6.0f} kHz    {r['max_error_dB']:<16.6f} {r['max_error_dB']*1e6:<16.2f} {r['combined_gain_dB']:<+14.4f}")
    
    print(f"\nDual biquads within 0.005 dB target? ", end="")
    all_pass = all(r['max_error_dB'] < 0.005 for r in dual_results)
    print("YES ✓" if all_pass else "NO ✗")
    
    plt.show()
