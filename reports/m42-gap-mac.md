# m42 (Mac side): stage-by-stage check of the cross-machine logit gap on FF++ original 008.mp4

Raw: `reports/data/m42_gap_mac.json` (script `scripts/m42_gap.py --machine mac`; hashes and numbers only). Frozen checkpoint `layer1_v1` (SHA-256 `5b561418...d50c8`). The ASUS half has to be run on the ASUS machine with the same script (`--machine asus`); until then the Mac numbers have no counterpart in this file.

| stage | Mac value |
|---|---|
| source `008.mp4` | SHA-256 `b2bf7a47ad63091730b9aaeeeb658fac3953af501084c3a6943cdb25513d6fe5`, 1,037,577 bytes; h264 High 4:4:4 Predictive, yuv444p, 640x480, 25/1 fps, 637 frames, 25.48 s, stream bit rate 323,130 |
| N2 re-encode (ffmpeg 9.0.2, libx264 core 165) | SHA-256 `d2ce3dcceddaec28131a936d06087dfd15659bebf2e97741022464a3e3ed4012`, 310,301 bytes; h264 High, yuv420p, 342x256, 24/1 fps, 612 frames, 25.5 s, stream bit rate 94,851 |
| sampler frame indices | 0, 87, 174, 261, 349, 436, 523, 611 (612 decoded) |
| 8x224x224x3 uint8 array | SHA-256 `906ff0371f1000c435bce5a67a8d21088fef80675e16cd89968a81b02918f1a4` |
| per-frame mean pixel | 118.053, 118.4151, 129.8317, 121.5074, 128.6772, 120.2789, 118.9859, 117.5301 |
| stored r2 master (`pixels_n2/ffpp/f7/...png`) | file SHA-256 `6fc4a854fca09ac11e792468dc00b8332ab586485028d52165a77887f8669ecb`; decoded array hash **identical** to the fresh encode (max pixel difference 0) |

Logits (fp32, frozen checkpoint, mean-frame embedding L2 norm 8.317235 in all four cases):

| pixels | MPS | CPU |
|---|---|---|
| fresh encode | -2.613387 | -2.613376 |
| stored master | -2.613387 | -2.613376 |

First 8 embedding values (MPS, fresh): 0.584105, 0.317274, -0.383832, 0.618629, -0.163337, 0.489321, -0.138984, 0.213803 (CPU differs in the sixth decimal at most).

## What this shows, and what it does not
- On the Mac the fresh encode reproduces the stored master bit for bit, and MPS vs CPU differ by 1.1e-5 in the logit. So **device arithmetic on the Mac is not a source of a 0.21 shift**; the Mac logit is stable at -2.6134 whichever way it is computed.
- The ASUS value (-2.4017, `asus_infer_check.json`) therefore differs from a Mac value that is internally consistent. The remaining candidates are the pixels the ASUS pipeline produced (different ffmpeg 7.1.1 / libx264 core 164 encode, or decode) and CUDA vs CPU arithmetic on the ASUS. This file cannot tell them apart: that needs the ASUS run of the same script, whose re-encode hash and pixel-array hash can be compared with the values above (a different pixel hash would locate the gap in the encoder; the same hash with a different logit would locate it in the model arithmetic).
- Not tested: whether the ASUS `008.mp4` has the same SHA-256 as the Mac source.
