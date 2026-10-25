# Paired AUC differences on the same test videos (generated; paired tests from m30 and m31)

delta = AUC(a) - AUC(b) with its 95% bootstrap CI; sign_flip_frac = fraction of resamples whose sign flips (small = stable). Test-sample noise only, one seed per model.

| pair | set | n | AUC a | AUC b | delta [95% CI] | sign flips | source |
|---|---|---|---|---|---|---|---|
| C vs C2 | scene test_seen r2 | 6953 | 0.887 | 0.917 | -0.030 [-0.035, -0.025] | 0.000 | m30_paired.json |
| C vs C2 | scene Mora hold-out r2 | 5341 | 0.942 | 0.969 | -0.027 [-0.032, -0.023] | 0.000 | m30_paired.json |
| C vs C2 | scene Mora hold-out r1 | 5341 | 0.934 | 0.932 | +0.002 [-0.003, +0.008] | 0.210 | m30_paired.json |
| C vs C2 | scene sub3k r2 | 2999 | 0.885 | 0.917 | -0.032 [-0.039, -0.025] | 0.000 | m30_paired.json |
| C vs C2 | scene sub3k r1 | 2999 | 0.869 | 0.878 | -0.008 [-0.015, -0.001] | 0.015 | m30_paired.json |
| C vs C2 | face test_seen r2 | 258 | 0.514 | 0.548 | -0.035 [-0.059, -0.012] | 0.004 | m30_paired.json |
| C vs C2 | face simswap hold-out r2 | 555 | 0.481 | 0.439 | +0.042 [+0.027, +0.058] | 0.000 | m30_paired.json |
| C vs C2 | face all-data secondary r2 | 774 | 0.501 | 0.496 | +0.005 [-0.007, +0.017] | 0.229 | m30_paired.json |
| C vs C2 | face overall r2 | 8537 | 0.502 | 0.509 | -0.007 [-0.013, +0.001] | 0.041 | m30_paired.json |
| C vs C2 | face test_seen r1 | 258 | 0.527 | 0.575 | -0.048 [-0.073, -0.026] | 0.000 | m30_paired.json |
| C vs C2 | face simswap hold-out r1 | 555 | 0.483 | 0.475 | +0.008 [-0.006, +0.021] | 0.128 | m30_paired.json |
| C vs C2 | face all-data secondary r1 | 774 | 0.506 | 0.522 | -0.015 [-0.028, -0.004] | 0.004 | m30_paired.json |
| C vs C2 | CoCoVideo test r2 | 2571 | 0.522 | 0.539 | -0.017 [-0.022, -0.013] | 0.000 | m30_paired.json |
| C vs C2 | CoCoVideo Jimeng hold-out r2 | 1975 | 0.561 | 0.590 | -0.029 [-0.035, -0.023] | 0.000 | m30_paired.json |
| C vs C2 | CoCoVideo Vivago (exploratory) r2 | 2000 | 0.527 | 0.565 | -0.039 [-0.046, -0.031] | 0.000 | m30_paired.json |
| C vs C2 | DF26 open-weight pooled r2 | 1897 | 0.523 | 0.563 | -0.040 [-0.067, -0.013] | 0.003 | m30_paired.json |
| C vs C2 | DF26 closed-source pooled r2 | 1065 | 0.722 | 0.681 | +0.041 [+0.015, +0.069] | 0.000 | m30_paired.json |
| C vs C2 | CoCoVideo test r1 | 2571 | 0.547 | 0.592 | -0.045 [-0.052, -0.038] | 0.000 | m30_paired.json |
| C vs C2 | CoCoVideo Jimeng hold-out r1 | 1975 | 0.579 | 0.617 | -0.038 [-0.045, -0.031] | 0.000 | m30_paired.json |
| C vs C2 | CoCoVideo Vivago (exploratory) r1 | 2000 | 0.509 | 0.497 | +0.012 [+0.003, +0.020] | 0.003 | m30_paired.json |
| C vs C2 | DF26 open-weight pooled r1 | 1897 | 0.500 | 0.495 | +0.005 [-0.023, +0.033] | 0.364 | m30_paired.json |
| C vs C2 | DF26 closed-source pooled r1 | 1065 | 0.670 | 0.503 | +0.167 [+0.139, +0.197] | 0.000 | m30_paired.json |
| C2 vs E | scene test_seen r2 | 6953 | 0.917 | 0.909 | +0.008 [+0.003, +0.012] | 0.001 | m30_paired.json |
| C2 vs E | scene Mora hold-out r2 | 5341 | 0.969 | 0.944 | +0.025 [+0.021, +0.029] | 0.000 | m30_paired.json |
| C2 vs E | scene Mora hold-out r1 | 5341 | 0.932 | 0.920 | +0.012 [+0.007, +0.018] | 0.000 | m30_paired.json |
| C2 vs E | scene sub3k r2 | 2999 | 0.917 | 0.907 | +0.010 [+0.004, +0.017] | 0.000 | m30_paired.json |
| C2 vs E | scene sub3k r1 | 2999 | 0.878 | 0.872 | +0.006 [-0.001, +0.013] | 0.056 | m30_paired.json |
| C2 vs E | face test_seen r2 | 258 | 0.548 | 0.715 | -0.167 [-0.215, -0.113] | 0.000 | m30_paired.json |
| C2 vs E | face simswap hold-out r2 | 555 | 0.439 | 0.793 | -0.353 [-0.383, -0.327] | 0.000 | m30_paired.json |
| C2 vs E | face all-data secondary r2 | 774 | 0.496 | 0.750 | -0.254 [-0.279, -0.231] | 0.000 | m30_paired.json |
| C2 vs E | face overall r2 | 8537 | 0.509 | 0.820 | -0.311 [-0.324, -0.299] | 0.000 | m30_paired.json |
| C2 vs E | face test_seen r1 | 258 | 0.575 | 0.748 | -0.173 [-0.225, -0.119] | 0.000 | m30_paired.json |
| C2 vs E | face simswap hold-out r1 | 555 | 0.475 | 0.813 | -0.338 [-0.366, -0.314] | 0.000 | m30_paired.json |
| C2 vs E | face all-data secondary r1 | 774 | 0.522 | 0.779 | -0.258 [-0.282, -0.233] | 0.000 | m30_paired.json |
| C2 vs E | CoCoVideo test r2 | 2571 | 0.539 | 0.529 | +0.010 [+0.005, +0.016] | 0.000 | m30_paired.json |
| C2 vs E | CoCoVideo Jimeng hold-out r2 | 1975 | 0.590 | 0.566 | +0.024 [+0.018, +0.031] | 0.000 | m30_paired.json |
| C2 vs E | CoCoVideo Vivago (exploratory) r2 | 2000 | 0.565 | 0.556 | +0.009 [-0.004, +0.020] | 0.083 | m30_paired.json |
| C2 vs E | DF26 open-weight pooled r2 | 1897 | 0.563 | 0.558 | +0.005 [-0.035, +0.043] | 0.404 | m30_paired.json |
| C2 vs E | DF26 closed-source pooled r2 | 1065 | 0.681 | 0.533 | +0.148 [+0.108, +0.191] | 0.000 | m30_paired.json |
| C2 vs E | CoCoVideo test r1 | 2571 | 0.592 | 0.590 | +0.001 [-0.007, +0.010] | 0.364 | m30_paired.json |
| C2 vs E | CoCoVideo Jimeng hold-out r1 | 1975 | 0.617 | 0.609 | +0.008 [-0.000, +0.016] | 0.029 | m30_paired.json |
| C2 vs E | CoCoVideo Vivago (exploratory) r1 | 2000 | 0.497 | 0.514 | -0.017 [-0.029, -0.006] | 0.002 | m30_paired.json |
| C2 vs E | DF26 open-weight pooled r1 | 1897 | 0.495 | 0.561 | -0.066 [-0.105, -0.026] | 0.001 | m30_paired.json |
| C2 vs E | DF26 closed-source pooled r1 | 1065 | 0.503 | 0.502 | +0.000 [-0.044, +0.046] | 0.494 | m30_paired.json |
| D vs E | scene test_seen r2 | 6953 | 0.618 | 0.909 | -0.291 [-0.302, -0.278] | 0.000 | m30_paired.json |
| D vs E | scene Mora hold-out r2 | 5341 | 0.543 | 0.944 | -0.401 [-0.418, -0.384] | 0.000 | m30_paired.json |
| D vs E | scene Mora hold-out r1 | 5341 | 0.425 | 0.920 | -0.495 [-0.514, -0.477] | 0.000 | m30_paired.json |
| D vs E | scene sub3k r2 | 2999 | 0.592 | 0.907 | -0.315 [-0.337, -0.295] | 0.000 | m30_paired.json |
| D vs E | scene sub3k r1 | 2999 | 0.512 | 0.872 | -0.360 [-0.383, -0.337] | 0.000 | m30_paired.json |
| D vs E | face test_seen r2 | 258 | 0.742 | 0.715 | +0.027 [-0.010, +0.064] | 0.081 | m30_paired.json |
| D vs E | face simswap hold-out r2 | 555 | 0.862 | 0.793 | +0.070 [+0.048, +0.092] | 0.000 | m30_paired.json |
| D vs E | face all-data secondary r2 | 774 | 0.801 | 0.750 | +0.051 [+0.031, +0.072] | 0.000 | m30_paired.json |
| D vs E | face overall r2 | 8537 | 0.878 | 0.820 | +0.058 [+0.048, +0.068] | 0.000 | m30_paired.json |
| D vs E | face test_seen r1 | 258 | 0.756 | 0.748 | +0.008 [-0.029, +0.043] | 0.341 | m30_paired.json |
| D vs E | face simswap hold-out r1 | 555 | 0.874 | 0.813 | +0.062 [+0.041, +0.081] | 0.000 | m30_paired.json |
| D vs E | face all-data secondary r1 | 774 | 0.815 | 0.779 | +0.035 [+0.015, +0.056] | 0.002 | m30_paired.json |
| D vs E | CoCoVideo test r2 | 2571 | 0.609 | 0.529 | +0.080 [+0.067, +0.092] | 0.000 | m30_paired.json |
| D vs E | CoCoVideo Jimeng hold-out r2 | 1975 | 0.586 | 0.566 | +0.020 [+0.009, +0.033] | 0.000 | m30_paired.json |
| D vs E | CoCoVideo Vivago (exploratory) r2 | 2000 | 0.552 | 0.556 | -0.004 [-0.018, +0.008] | 0.244 | m30_paired.json |
| D vs E | DF26 open-weight pooled r2 | 1897 | 0.527 | 0.558 | -0.031 [-0.066, +0.005] | 0.044 | m30_paired.json |
| D vs E | DF26 closed-source pooled r2 | 1065 | 0.418 | 0.533 | -0.115 [-0.151, -0.075] | 0.000 | m30_paired.json |
| D vs E | CoCoVideo test r1 | 2571 | 0.621 | 0.590 | +0.031 [+0.017, +0.044] | 0.000 | m30_paired.json |
| D vs E | CoCoVideo Jimeng hold-out r1 | 1975 | 0.595 | 0.609 | -0.014 [-0.028, +0.000] | 0.030 | m30_paired.json |
| D vs E | CoCoVideo Vivago (exploratory) r1 | 2000 | 0.522 | 0.514 | +0.008 [-0.007, +0.022] | 0.151 | m30_paired.json |
| D vs E | DF26 open-weight pooled r1 | 1897 | 0.537 | 0.561 | -0.025 [-0.061, +0.013] | 0.093 | m30_paired.json |
| D vs E | DF26 closed-source pooled r1 | 1065 | 0.366 | 0.502 | -0.137 [-0.177, -0.094] | 0.000 | m30_paired.json |
| F vs E | scene test_seen r2 | 6953 | 0.921 | 0.909 | +0.013 [+0.008, +0.017] | 0.000 | m31_paired.json |
| F vs E | scene Mora hold-out r2 | 5341 | 0.931 | 0.944 | -0.013 [-0.020, -0.007] | 0.000 | m31_paired.json |
| F vs E | scene Mora hold-out r1 | 5341 | 0.837 | 0.920 | -0.082 [-0.092, -0.073] | 0.000 | m31_paired.json |
| F vs E | scene sub3k r2 | 2999 | 0.916 | 0.907 | +0.009 [+0.001, +0.017] | 0.011 | m31_paired.json |
| F vs E | scene sub3k r1 | 2999 | 0.871 | 0.872 | -0.001 [-0.009, +0.008] | 0.453 | m31_paired.json |
| F vs E | face test_seen r2 | 258 | 0.738 | 0.715 | +0.023 [-0.009, +0.056] | 0.089 | m31_paired.json |
| F vs E | face simswap hold-out r2 | 555 | 0.751 | 0.793 | -0.041 [-0.065, -0.020] | 0.000 | m31_paired.json |
| F vs E | face all-data secondary r2 | 774 | 0.735 | 0.750 | -0.015 [-0.034, +0.005] | 0.075 | m31_paired.json |
| F vs E | face overall r2 | 8537 | 0.805 | 0.820 | -0.015 [-0.025, -0.006] | 0.001 | m31_paired.json |
| F vs E | face test_seen r1 | 258 | 0.767 | 0.748 | +0.019 [-0.014, +0.052] | 0.139 | m31_paired.json |
| F vs E | face simswap hold-out r1 | 555 | 0.781 | 0.813 | -0.032 [-0.053, -0.009] | 0.003 | m31_paired.json |
| F vs E | face all-data secondary r1 | 774 | 0.769 | 0.779 | -0.011 [-0.030, +0.011] | 0.146 | m31_paired.json |
| F vs E | CoCoVideo test r2 | 2571 | 0.804 | 0.529 | +0.275 [+0.263, +0.288] | 0.000 | m31_paired.json |
| F vs E | CoCoVideo Jimeng hold-out r2 | 1975 | 0.771 | 0.566 | +0.205 [+0.193, +0.219] | 0.000 | m31_paired.json |
| F vs E | CoCoVideo Vivago (exploratory) r2 | 2000 | 0.691 | 0.556 | +0.135 [+0.122, +0.149] | 0.000 | m31_paired.json |
| F vs E | DF26 open-weight pooled r2 | 1897 | 0.619 | 0.558 | +0.061 [+0.031, +0.089] | 0.000 | m31_paired.json |
| F vs E | DF26 closed-source pooled r2 | 1065 | 0.511 | 0.533 | -0.022 [-0.056, +0.011] | 0.104 | m31_paired.json |
| F vs E | CoCoVideo test r1 | 2571 | 0.815 | 0.590 | +0.225 [+0.212, +0.238] | 0.000 | m31_paired.json |
| F vs E | CoCoVideo Jimeng hold-out r1 | 1975 | 0.783 | 0.609 | +0.174 [+0.162, +0.187] | 0.000 | m31_paired.json |
| F vs E | CoCoVideo Vivago (exploratory) r1 | 2000 | 0.719 | 0.514 | +0.205 [+0.191, +0.220] | 0.000 | m31_paired.json |
| F vs E | DF26 open-weight pooled r1 | 1897 | 0.635 | 0.561 | +0.074 [+0.048, +0.101] | 0.000 | m31_paired.json |
| F vs E | DF26 closed-source pooled r1 | 1065 | 0.511 | 0.502 | +0.009 [-0.023, +0.042] | 0.278 | m31_paired.json |
| F vs C2 | scene test_seen r2 | 6953 | 0.921 | 0.917 | +0.005 [-0.000, +0.010] | 0.031 | m31_paired.json |
| F vs C2 | scene Mora hold-out r2 | 5341 | 0.931 | 0.969 | -0.038 [-0.045, -0.032] | 0.000 | m31_paired.json |
| F vs C2 | scene Mora hold-out r1 | 5341 | 0.837 | 0.932 | -0.094 [-0.105, -0.085] | 0.000 | m31_paired.json |
| F vs C2 | scene sub3k r2 | 2999 | 0.916 | 0.917 | -0.001 [-0.009, +0.007] | 0.393 | m31_paired.json |
| F vs C2 | scene sub3k r1 | 2999 | 0.871 | 0.878 | -0.006 [-0.016, +0.002] | 0.086 | m31_paired.json |
| F vs C2 | face test_seen r2 | 258 | 0.738 | 0.548 | +0.190 [+0.140, +0.240] | 0.000 | m31_paired.json |
| F vs C2 | face simswap hold-out r2 | 555 | 0.751 | 0.439 | +0.312 [+0.285, +0.343] | 0.000 | m31_paired.json |
| F vs C2 | face all-data secondary r2 | 774 | 0.735 | 0.496 | +0.240 [+0.215, +0.267] | 0.000 | m31_paired.json |
| F vs C2 | face overall r2 | 8537 | 0.805 | 0.509 | +0.296 [+0.283, +0.308] | 0.000 | m31_paired.json |
| F vs C2 | face test_seen r1 | 258 | 0.767 | 0.575 | +0.192 [+0.142, +0.240] | 0.000 | m31_paired.json |
| F vs C2 | face simswap hold-out r1 | 555 | 0.781 | 0.475 | +0.306 [+0.282, +0.334] | 0.000 | m31_paired.json |
| F vs C2 | face all-data secondary r1 | 774 | 0.769 | 0.522 | +0.247 [+0.222, +0.271] | 0.000 | m31_paired.json |
| F vs C2 | CoCoVideo test r2 | 2571 | 0.804 | 0.539 | +0.265 [+0.252, +0.278] | 0.000 | m31_paired.json |
| F vs C2 | CoCoVideo Jimeng hold-out r2 | 1975 | 0.771 | 0.590 | +0.181 [+0.168, +0.195] | 0.000 | m31_paired.json |
| F vs C2 | CoCoVideo Vivago (exploratory) r2 | 2000 | 0.691 | 0.565 | +0.126 [+0.112, +0.142] | 0.000 | m31_paired.json |
| F vs C2 | DF26 open-weight pooled r2 | 1897 | 0.619 | 0.563 | +0.056 [+0.017, +0.093] | 0.004 | m31_paired.json |
| F vs C2 | DF26 closed-source pooled r2 | 1065 | 0.511 | 0.681 | -0.170 [-0.209, -0.129] | 0.000 | m31_paired.json |
| F vs C2 | CoCoVideo test r1 | 2571 | 0.815 | 0.592 | +0.223 [+0.211, +0.236] | 0.000 | m31_paired.json |
| F vs C2 | CoCoVideo Jimeng hold-out r1 | 1975 | 0.783 | 0.617 | +0.166 [+0.151, +0.180] | 0.000 | m31_paired.json |
| F vs C2 | CoCoVideo Vivago (exploratory) r1 | 2000 | 0.719 | 0.497 | +0.222 [+0.208, +0.238] | 0.000 | m31_paired.json |
| F vs C2 | DF26 open-weight pooled r1 | 1897 | 0.635 | 0.495 | +0.141 [+0.101, +0.180] | 0.000 | m31_paired.json |
| F vs C2 | DF26 closed-source pooled r1 | 1065 | 0.511 | 0.503 | +0.008 [-0.034, +0.051] | 0.341 | m31_paired.json |
