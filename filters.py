"""
The filters, as numbers. Each is (b, a) for scipy.signal.lfilter(b, a, x), except the XG-7001
one, which is a list of two such pairs, to be run one after the other.

FILTERS[rate][name] are the ones in use: each reads 0 dB at 1 kHz, except the XG-7001 one,
which reads +0.264 dB at 1 kHz and 0 dB at the top. An inverse is the same filter with b and
a swapped. The XG-7001 one has no inverse, because it takes 0 Hz and 8.72 Hz out completely.

OTHER_192K_TREBLE are 192 kHz treble filters that were worked out and not chosen, kept so
that check_levels.py can show them side by side.

TREBLE_96K_20KHZ_FIT is the 96 kHz treble filter fitted from 20 Hz to 20 kHz: Wurcer's
published design, in use before the longer one. search_longer.py shows the two side by side.

XG7001_FIRST_ORDER_96K is the record's bass boost alone, at 96 kHz: the filter in use before
search_xg7001.py's, and the curve that script copies from 20 Hz up.
"""

FILTERS = {
    96000: {
        # search_longer.py: four poles and four zeros, so five numbers in each list, fitted from
        # 20 Hz to 47.6 kHz. Added 2026-12-14. The 20 kHz fit is TREBLE_96K_20KHZ_FIT, below.
        "riaa_treble": ([0.1240729521187305, 0.2627542105600484, 0.1814064007739998,
                        0.04361691509391463, 0.002194784870810572],
                       [1.0, 1.068692160368992, -0.5395564770449256,
                        -0.8042083326076942, -0.1694053368876787]),
        # Wurcer's published 96 kHz design (Table b-3)
        "riaa_bass": ([0.908612614639649, -0.522931473883012, -0.344913691685509],
                     [1.0, -0.60450091, -0.39094593]),
        # bass with both turnover frequencies doubled; from found/double_lf_biquad_optimizer.py
        "ortofon_flokason": ([0.73137993061956, -0.3906379707182, -0.27569578143734],
                            [1.0, -0.59106473412185, -0.39977762693709]),
        # search_xg7001.py: two filters, run one after the other. The boost XG7001_FIRST_ORDER_96K from
        # 20 Hz up, with the rumble below it at least 25 dB down. Added 2026-12-16.
        "xg7001": [([1.007366763971963, -1.9983927377932664, 0.9910259738213035],
                    [1.0, -1.998520710661794, 0.9985214703370738]),
                   ([1.0, -1.9999996744467519, 1.0],
                    [1.0, -1.9995897532035234, 0.9995904946390993])],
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
        # search_xg7001.py: two filters, run one after the other. Added 2026-12-16.
        "xg7001": [([1.0040750448882627, -1.999253313233045, 0.9951782683447823],
                    [1.0, -1.9991948616183244, 0.9991950866894307]),
                   ([1.0, -1.9999999035799514, 1.0],
                    [1.0, -1.9997768995315128, 0.9997771191451345])],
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
        # search_xg7001.py: two filters, run one after the other. Added 2026-12-16.
        "xg7001": [([1.0037555384663568, -1.9993368220684478, 0.9955812836020909],
                    [1.0, -1.9992602717172985, 0.999260461706387]),
                   ([1.0, -1.9999999186116861, 1.0],
                    [1.0, -1.9997950409839318, 0.9997952263618116])],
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

# The 96 kHz treble filter fitted from 20 Hz to 20 kHz: Wurcer's published design (Linear Audio 10, Table b-2)
TREBLE_96K_20KHZ_FIT = ([0.125497963890536, 0.0458786797031512, 0.0018820452752401],
                        [1.0, -0.66168391, -0.18158841])

# The XG-7001's bass boost alone, at 96 kHz: turns over at 250 Hz, levels off at 2.5 Hz. Courtesy of
# @stereoplay on Audio Science Review: https://www.audiosciencereview.com/forum/index.php?members/37644/
XG7001_FIRST_ORDER_96K = ([1.00809, -0.9917285],
                          [1.0, -0.9998364])

# The pole and zero frequencies behind each treble filter that search.py found: (poles Hz, zeros Hz).
# search.py starts from these among its other points, so that a rerun shows nothing better is found.
TREBLE_FOUND_AT_HZ = {
    176400: ([2121.114725, 89780.10356], [62265.548763, 113716.965919]),
    192000: ([2121.240818768802, 95298.0451516741], [67436.78008577552, 120741.06623663173]),
}

# The same for the longer treble filter that search_longer.py found: (poles Hz, zeros Hz).
TREBLE_LONGER_FOUND_AT_HZ = {
    96000: ([2120.006582837804, 186458.0133440221, 55732.14693384434, 827993.387349632],
            [848892.681681217, 34978.36639655016, 68335.53117605261, 202506.27655799838]),
}
