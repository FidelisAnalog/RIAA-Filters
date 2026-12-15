#!/usr/bin/env python3
"""
RIAA Biquad Filter Generator - Wurcer Methodology
==================================================

Generates IIR biquad coefficients for RIAA playback (de-emphasis).

USAGE:
    result = generate_riaa(96000)
    
    # Single biquad: freqz(a, b) or lfilter(a, b, x)
    # Dual biquad:   freqz(b, a) or lfilter(b, a, x) for each section

Reference: Scott Wurcer, Linear Audio Volume 10, 2015
"""

from numpy import (array, poly, pi, exp, log10, angle, unwrap, linspace, 
                   argmin, polyfit, ptp, arctan, inf, ones, complex128, errstate,
                   isnan, isinf, roots)
from scipy.optimize import brute, fmin
from scipy.signal import freqz

# RIAA time constants
T1 = 3180e-6   # 50.05 Hz 
T2 = 318e-6    # 500.5 Hz
T3 = 75e-6     # 2122 Hz

F1 = 1 / (2 * pi * T1)  # 50.048724 Hz
F2 = 1 / (2 * pi * T2)  # 500.48724 Hz  
F3 = 1 / (2 * pi * T3)  # 2122.0659 Hz

# Wurcer's published (for verification)
WURCER_SINGLE = {
    96000: {'a': [1., -0.85352776, -0.11046426], 'b': [1., -1.866632, 0.86705829]},
    192000: {'a': [1., -0.87968338, -0.10237808], 'b': [1., -1.93126252, 0.93137234]}
}
WURCER_DUAL = {
    96000: {
        'high_cut': {'a': [1., -0.66168391, -0.18158841], 'b': [1., 0.3655731, 0.01499662]},
        'low_shelf': {'a': [1., -0.60450091, -0.39094593], 'b': [1., -0.57552742, -0.37960478]}
    }
}


def bilinear_z(f_hz, fs):
    """Bilinear transform: s-domain frequency to z-domain location"""
    if f_hz == inf or f_hz > fs * 10:
        return -1.0
    return ((fs/pi) - f_hz) / ((fs/pi) + f_hz)


def Fz_playback_dB(poles_hz, zeros_hz, f, fs):
    """Z-domain PLAYBACK magnitude: H = prod(z-pole) / prod(z-zero)"""
    omega = 2*pi*f/fs
    H = ones(len(f), dtype=complex128)
    for p in poles_hz:
        H = H * (exp(1j*omega) - bilinear_z(p, fs))
    for z in zeros_hz:
        H = H / (exp(1j*omega) - bilinear_z(z, fs))
    return 20*log10(abs(H))


def riaa_phase_deg(f):
    """RIAA playback phase in degrees"""
    w = 2*pi*array(f, dtype=float)
    return (arctan(T2*w) - arctan(T1*w) - arctan(T3*w)) * 180/pi


def measure_error(b, a, fs, use_ba=False):
    """Measure magnitude and phase error vs RIAA prototype"""
    if use_ba:
        w, H = freqz(b, a, worN=16384, fs=fs)
    else:
        w, H = freqz(a, b, worN=16384, fs=fs)
    
    mask = (w >= 20) & (w <= 20000)
    f = w[mask]
    idx_1k = argmin(abs(w - 1000))
    
    # Magnitude
    mag = 20*log10(abs(H)) - 20*log10(abs(H[idx_1k]))
    ref = 20*log10(abs((1 + 1j*2*pi*f*T2) / ((1 + 1j*2*pi*f*T1) * (1 + 1j*2*pi*f*T3))))
    ref = ref - ref[argmin(abs(f - 1000))]
    mag_err = ptp((mag[mask] - ref) * 1000)
    
    # Phase
    phase = unwrap(angle(H[mask])) * 180/pi
    ref_phase = riaa_phase_deg(f)
    phase_diff = phase - ref_phase
    omega = 2*pi*f
    c = polyfit(omega, phase_diff, 1)
    phase_err = ptp(phase_diff - (c[0]*omega + c[1]))
    
    gain = 20*log10(abs(H[idx_1k]))
    return mag_err, phase_err, gain


def optimize_single_biquad(fs):
    """
    Single biquad optimization.
    Returns (a, b) where freqz(a, b) gives playback response.
    
    Playback structure:
      - Transfer function zeros at ~500 Hz (RIAA) + auxiliary (in numerator 'a')
      - Transfer function poles at ~50 Hz, ~2122 Hz (RIAA) (in denominator 'b')
    """
    flog = linspace(log10(20), log10(20000), 400)
    f = 10.0 ** flog
    idx_1k = argmin(abs(f - 1000))
    
    # Target: RIAA playback
    target = 20*log10(abs((1 + 1j*2*pi*f*T2) / ((1 + 1j*2*pi*f*T1) * (1 + 1j*2*pi*f*T3))))
    target = target - target[idx_1k]
    
    # Playback: zeros at 500.5 Hz + auxiliary; poles at 50.05, 2122 Hz
    z1_nom = F2       # 500.5 Hz - RIAA
    z2_nom = fs / 2   # auxiliary
    p1_nom = F1       # 50.05 Hz - RIAA  
    p2_nom = F3       # 2122 Hz - RIAA
    
    def error(x):
        zeros = [z1_nom * x[0], z2_nom * x[1]]
        poles = [p1_nom * x[2], p2_nom * x[3]]
        
        omega = 2*pi*f/fs
        H = ones(len(f), dtype=complex128)
        for z in zeros:
            H = H * (exp(1j*omega) - bilinear_z(z, fs))
        for p in poles:
            H = H / (exp(1j*omega) - bilinear_z(p, fs))
        
        if any(isnan(H)) or any(isinf(H)):
            return 1e10
        
        resp = 20*log10(abs(H))
        return ptp(target - (resp - resp[idx_1k]))
    
    # Wurcer's published: zeros ~[502, 38433], poles ~[50, 2126]
    # So ratios: z2 ~0.80, others ~1.0
    r = brute(error, ((0.95,1.05),(0.75,0.85),(0.95,1.05),(0.95,1.05)), Ns=15, finish=None)
    r = fmin(error, r, disp=False)
    
    zeros = [z1_nom * r[0], z2_nom * r[1]]
    poles = [p1_nom * r[2], p2_nom * r[3]]
    
    # Convert to coefficients
    # For freqz(a, b): a=numerator (has zeros), b=denominator (has poles)
    z_z = [bilinear_z(z, fs) for z in zeros]
    z_p = [bilinear_z(p, fs) for p in poles]
    a = array(poly(z_z)); a = a/a[0]  # numerator has zeros
    b = array(poly(z_p)); b = b/b[0]  # denominator has poles
    
    return {'a': a, 'b': b, 'zeros_hz': zeros, 'poles_hz': poles}


def optimize_dual_biquad(fs):
    """
    Dual biquad optimization (high-cut + low-shelf).
    Returns sections where freqz(b, a) gives playback response.
    """
    flog = linspace(log10(20), log10(20000), 400)
    f = 10.0 ** flog
    idx_1k = argmin(abs(f - 1000))
    
    # HIGH-CUT: handles 2122 Hz rolloff
    # Playback structure: poles (auxiliary), zeros (one at 2122 + auxiliary)
    hc_target = -10*log10(1 + (2*pi*f*T3)**2)
    hc_target = hc_target - hc_target[idx_1k]
    
    z1_nom = F3  # 2122 Hz
    aux_nom = fs * 0.5
    
    def hc_error(x):
        zeros = [z1_nom * x[0], aux_nom * x[1]]
        poles = [aux_nom * x[2], aux_nom * x[3]]
        resp = Fz_playback_dB(poles, zeros, f, fs)
        return ptp(hc_target - (resp - resp[idx_1k]))
    
    r = brute(hc_error, ((0.95,1.05),(0.9,1.1),(0.6,0.8),(1.1,1.4)), Ns=15, finish=None)
    r = fmin(hc_error, r, disp=False)
    
    hc_zeros = [z1_nom * r[0], aux_nom * r[1]]
    hc_poles = [aux_nom * r[2], aux_nom * r[3]]
    
    # LOW-SHELF: handles 50/500 Hz shelf
    # Playback structure: poles (500 Hz + aux), zeros (50 Hz + aux)
    ls_target = 10*log10((1 + (2*pi*f*T2)**2) / (1 + (2*pi*f*T1)**2))
    ls_target = ls_target - ls_target[idx_1k]
    
    z1_nom = F1  # 50 Hz
    p1_nom = F2  # 500 Hz
    aux_nom = fs * 0.7
    
    def ls_error(x):
        zeros = [z1_nom * x[0], aux_nom * x[1]]
        poles = [p1_nom * x[2], aux_nom * x[3]]
        resp = Fz_playback_dB(poles, zeros, f, fs)
        return ptp(ls_target - (resp - resp[idx_1k]))
    
    r = brute(ls_error, ((0.95,1.05),(0.95,1.05),(0.95,1.05),(0.95,1.05)), Ns=15, finish=None)
    r = fmin(ls_error, r, disp=False)
    
    ls_zeros = [z1_nom * r[0], aux_nom * r[1]]
    ls_poles = [p1_nom * r[2], aux_nom * r[3]]
    
    # Convert to coefficients
    # For dual playback: freqz(b, a) where b=poly(z_poles), a=poly(z_zeros)
    def to_coeffs(poles, zeros):
        z_p = [bilinear_z(p, fs) for p in poles]
        z_z = [bilinear_z(z, fs) for z in zeros]
        b = array(poly(z_p)); b = b/b[0]  # numerator = poles
        a = array(poly(z_z)); a = a/a[0]  # denominator = zeros
        return {'a': a, 'b': b, 'poles_hz': poles, 'zeros_hz': zeros}
    
    return {
        'high_cut': to_coeffs(hc_poles, hc_zeros),
        'low_shelf': to_coeffs(ls_poles, ls_zeros)
    }


def generate_riaa(fs, gain_dB=0.0, inverse=False):
    """
    Generate RIAA biquad coefficients.
    
    Args:
        fs: Sample rate in Hz
        gain_dB: Gain at 1 kHz (0 = normalized)
        inverse: If True, generate recording (pre-emphasis) instead of playback
    
    Returns dict with 'single' and 'dual' sections, each containing:
        - a, b: Coefficients
        - mag_err_mdB: Magnitude error vs prototype (mdB ptp)
        - phase_err_deg: Phase error vs prototype (degrees ptp)
    """
    curve_type = "RECORDING" if inverse else "PLAYBACK"
    
    print(f"\n{'='*70}")
    print(f"RIAA {curve_type} @ {fs/1000:.0f} kHz, {gain_dB:+.1f} dB @ 1kHz")
    print(f"{'='*70}")
    
    # Generate playback coefficients
    single = optimize_single_biquad(fs)
    dual = optimize_dual_biquad(fs)
    
    # Measure errors (always against playback prototype)
    s_mag, s_phase, s_gain = measure_error(single['b'], single['a'], fs, use_ba=False)
    
    # Dual combined response
    w, H_hc = freqz(dual['high_cut']['b'], dual['high_cut']['a'], worN=16384, fs=fs)
    _, H_ls = freqz(dual['low_shelf']['b'], dual['low_shelf']['a'], worN=16384, fs=fs)
    H = H_hc * H_ls
    
    mask = (w >= 20) & (w <= 20000)
    f = w[mask]
    idx_1k = argmin(abs(w - 1000))
    
    mag = 20*log10(abs(H)) - 20*log10(abs(H[idx_1k]))
    ref = 20*log10(abs((1 + 1j*2*pi*f*T2) / ((1 + 1j*2*pi*f*T1) * (1 + 1j*2*pi*f*T3))))
    ref = ref - ref[argmin(abs(f - 1000))]
    d_mag = ptp((mag[mask] - ref) * 1000)
    
    phase = unwrap(angle(H[mask])) * 180/pi
    ref_phase = riaa_phase_deg(f)
    phase_diff = phase - ref_phase
    omega = 2*pi*f
    c = polyfit(omega, phase_diff, 1)
    d_phase = ptp(phase_diff - (c[0]*omega + c[1]))
    d_gain = 20*log10(abs(H[idx_1k]))
    
    # Apply gain adjustment
    # First normalize to unity at 1kHz, then apply user's requested gain
    # Single biquad: apply full gain adjustment to numerator
    # Dual biquad: split gain adjustment evenly between sections (per Wurcer's recommendation)
    
    # Single: total adjustment = desired - inherent
    single_adjust_dB = gain_dB - s_gain
    single_gain_scale = 10**(single_adjust_dB / 20)
    
    # Dual: total adjustment = desired - inherent, split evenly
    dual_adjust_dB = gain_dB - d_gain
    half_adjust_dB = dual_adjust_dB / 2
    half_gain_scale = 10**(half_adjust_dB / 20)
    
    # For playback: single uses freqz(a,b), dual uses freqz(b,a)
    # For recording (inverse): swap a<->b
    
    if inverse:
        # Swap coefficients for recording curve
        single_a = single['b'] * single_gain_scale
        single_b = single['a'].copy()
        # Split gain evenly between two sections
        hc_a = dual['high_cut']['b'] * half_gain_scale
        hc_b = dual['high_cut']['a'].copy()
        ls_a = dual['low_shelf']['b'] * half_gain_scale
        ls_b = dual['low_shelf']['a'].copy()
        freqz_note_single = "freqz(a, b)"
        freqz_note_dual = "freqz(a, b) for each"
    else:
        # Playback: apply gain to numerator
        single_a = single['a'] * single_gain_scale
        single_b = single['b'].copy()
        # Split gain evenly between two sections
        hc_a = dual['high_cut']['a'].copy()
        hc_b = dual['high_cut']['b'] * half_gain_scale
        ls_a = dual['low_shelf']['a'].copy()
        ls_b = dual['low_shelf']['b'] * half_gain_scale
        freqz_note_single = "freqz(a, b)"
        freqz_note_dual = "freqz(b, a) for each"
    
    # Output single biquad
    print(f"\nSINGLE BIQUAD ({freqz_note_single}):")
    print(f"  a = {[round(float(x), 10) for x in single_a]}")
    print(f"  b = {[round(float(x), 10) for x in single_b]}")
    print(f"  Magnitude: {s_mag:.2f} mdB ptp")
    print(f"  Phase: {s_phase:.3f}° ptp")
    
    # Output dual biquad
    print(f"\nDUAL BIQUAD ({freqz_note_dual}):")
    print(f"  High-cut a = {[round(float(x), 10) for x in hc_a]}")
    print(f"  High-cut b = {[round(float(x), 10) for x in hc_b]}")
    print(f"  Low-shelf a = {[round(float(x), 10) for x in ls_a]}")
    print(f"  Low-shelf b = {[round(float(x), 10) for x in ls_b]}")
    print(f"  Magnitude: {d_mag:.2f} mdB ptp")
    print(f"  Phase: {d_phase:.3f}° ptp")
    
    return {
        'single': {
            'a': single_a, 'b': single_b,
            'mag_err_mdB': s_mag, 'phase_err_deg': s_phase
        },
        'dual': {
            'high_cut': {'a': hc_a, 'b': hc_b},
            'low_shelf': {'a': ls_a, 'b': ls_b},
            'mag_err_mdB': d_mag, 'phase_err_deg': d_phase
        }
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Generate RIAA biquad coefficients (Wurcer methodology)',
        epilog="""
Examples:
  %(prog)s --fs 96000                    Playback, 0dB @ 1kHz
  %(prog)s --fs 96000 --gain 18.6        Playback, +18.6dB @ 1kHz  
  %(prog)s --fs 192000 --inverse         Recording curve
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    
    parser.add_argument('--fs', type=int, default=96000,
                        help='Sample rate in Hz (default: 96000)')
    parser.add_argument('--gain', type=float, default=0.0,
                        help='Gain at 1kHz in dB (default: 0)')
    parser.add_argument('--inverse', action='store_true',
                        help='Generate recording curve (pre-emphasis) instead of playback')
    
    args = parser.parse_args()
    
    print("RIAA Biquad Generator - Wurcer Methodology")
    print(f"RIAA: {F1:.4f} Hz, {F2:.4f} Hz, {F3:.4f} Hz")
    
    generate_riaa(args.fs, args.gain, args.inverse)
