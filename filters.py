"""
The filters, as numbers. Each is (b, a) for scipy.signal.lfilter(b, a, x).

FILTERS[rate][name] are the ones in use: each reads 0 dB at 1 kHz, except the XG-7001 one,
which reads +0.263 dB at 1 kHz and 0 dB at the top. An inverse is the same filter with b and
a swapped.

OTHER_192K_TREBLE are 192 kHz treble filters that were worked out and not chosen, kept so
that check_levels.py can show them side by side.
"""

FILTERS = {
    96000: {
        # Wurcer's published 96 kHz design (Linear Audio 10, Table b-2), fitted from 20 Hz to 20 kHz
        "riaa_treble": ([0.125497963890536, 0.0458786797031512, 0.0018820452752401],
                       [1.0, -0.66168391, -0.18158841]),
        # Wurcer's published 96 kHz design (Table b-3)
        "riaa_bass": ([0.908612614639649, -0.522931473883012, -0.344913691685509],
                     [1.0, -0.60450091, -0.39094593]),
        # bass with both turnover frequencies doubled; from found/double_lf_biquad_optimizer.py
        "ortofon_flokason": ([0.73137993061956, -0.3906379707182, -0.27569578143734],
                            [1.0, -0.59106473412185, -0.39977762693709]),
        # a bass boost that turns over at 250 Hz and levels off at 2.5 Hz; where the numbers came from is not known
        "xg7001": ([1.00809, -0.9917285],
                  [1.0, -0.9998364]),
    },
    176400: {
        # search.py, fitted from 20 Hz to 50 kHz. Added 2026-12-14.
        "riaa_treble": ([0.07032932075245871, 0.027466518942170618, 0.0012309462006170808],
                       [1.0, -0.69674359564522, -0.2136771476311]),
        # search.py, fitted from 20 Hz to 20 kHz
        "riaa_bass": ([0.9025701334986438, -0.7616444569768529, -0.12277004786350422],
                     [1.0, -0.85975184994654, -0.13822043129457]),
        # search.py, fitted from 20 Hz to 20 kHz
        "ortofon_flokason": ([0.7217379791932038, -0.5684519922583053, -0.12352319581985205],
                            [1.0, -0.81909239540313, -0.17671739852529]),
        # the 96 kHz filter's own pole and zero carried to 176.4 kHz (carry_xg7001.py)
        "xg7001": ([1.0043988058373827, -0.995494256162043],
                  [1.0, -0.9999109626668163]),
    },
    192000: {
        # search.py, fitted from 20 Hz to 50 kHz. Chosen 2026-12-14.
        "riaa_treble": ([0.0648684372540555, 0.02445827191073936, 0.0010458330602338172],
                       [1.0, -0.7143715651349059, -0.20387798734929968]),
        # found/riaa_192k_optimizer.py (2025), scaled to 0 dB at 1 kHz
        "riaa_bass": ([0.9019826370591387, -0.5369549362378594, -0.34468313894757874],
                     [1.0, -0.60991836665895, -0.38780944269036]),
        # found/double_lf_biquad_optimizer.py, its 192 kHz output
        "ortofon_flokason": ([0.7207990347280596, -0.38849216527059066, -0.29911791882441646],
                            [1.0, -0.56795182743937, -0.42737560868134]),
        # the 96 kHz filter's own pole and zero carried to 192 kHz (carry_xg7001.py)
        "xg7001": ([1.0040406902642318, -0.9958596056578715],
                  [1.0, -0.9999181966542432]),
    },
}

OTHER_192K_TREBLE = {
    # found/riaa_192k_optimizer.py, fitted from 20 Hz to 20 kHz, scaled to 0 dB at 1 kHz
    "2025 result file": ([0.06581487910163014, 0.010494944874676535, -0.0002563077542846732],
                        [1.0, -0.90742265176946, -0.02378011935447]),
    # found/riaa_biquad_optimizer.py, its 192 kHz treble, scaled
    "found multi-rate script": ([0.0663125301936894, 0.0029995362973389054, -0.0008705190445448079],
                               [1.0, -1.01006945469108, 0.07198111430946]),
    # found/wurcer_riaa_gen.py --fs 192000, its treble (printed to 10 digits), scaled
    "found generator": ([0.06685053846044427, 0.0244274190113011, 0.0017060343076125803],
                       [1.0, -0.6792455115, -0.2366404079]),
}

# The pole and zero frequencies behind each treble filter that search.py found: (poles Hz, zeros Hz).
# search.py starts from these among its other points, so that a rerun shows nothing better is found.
TREBLE_FOUND_AT_HZ = {
    176400: ([2121.114725, 89780.10356], [62265.548763, 113716.965919]),
    192000: ([2121.240818768802, 95298.0451516741], [67436.78008577552, 120741.06623663173]),
}
