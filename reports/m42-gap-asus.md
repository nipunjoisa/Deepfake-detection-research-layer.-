# m42 (ASUS) — cross-machine logit gap on FF++ original 008.mp4

Machine ASUS, 2026-10-27. Frozen checkpoint `C:\dfd-data\frozen\layer1_v1\best.pt` (SHA-256 `5b561418cebbc4940febddc1bc2c7786564049b5a04b2be78a1d8bbe617d50c8`), fp32, recipe r2. Numbers: `reports/data/m42_gap_asus.json`. Script: `C:\dfd-data\scratch\m42\m42_gap.py` (not committed, per the "JSON and note only" instruction).

## Result: the gap is in the pixels, not in the device
| Input pixels | CPU logit | CUDA logit | CPU vs CUDA |
|---|---|---|---|
| fresh ASUS encode (r2 run now) | -2.401711 | -2.401710 | 1e-6 |
| stored r2 master (`n2_lan.parquet`, from the LAN package) | -2.613382 | -2.613384 | 2e-6 |

* Fresh vs stored master: **0.211671 (CPU), 0.211674 (CUDA)**. This equals the Mac-vs-ASUS gap of 0.2117 you reported. So the Mac's logit for this video is consistent with it having scored the stored master (-2.6134), and the ASUS number of m41 (-2.40171) with scoring a fresh ASUS encode. I did not run anything on the Mac; that attribution of the stored master to the Mac build is from the LAN package's provenance, not measured here.
* Device effect (CPU vs CUDA, same pixels) is about 1e-6, about 5 orders of magnitude below the gap. Embedding L2 norms: 8.523965 (fresh), 8.317235 / 8.317236 (master).
* The two pixel arrays differ: **not equal**, max abs difference 29, mean abs difference 1.7875 (of 255), all 8 frames' means lower in the master by 0.29-0.36 (e.g. 118.4014 vs 118.0530 for frame 0). Same 8 frame indices (0, 87, 174, 261, 349, 436, 523, 611) and same decoded frame count (612) in both, so the sampler selects the same frames; the content of the N2 mp4 differs.
* The stored master's N2 mp4 had video bit rate 94,851 bps (manifest); the fresh ASUS encode has 94,879 bps (ffprobe stream). Different bit rates from the same command and source point to different encoder builds (x264 / ffmpeg). The N2 mp4 behind the master is not stored, so its build string cannot be read, and the cause is **inferred, not shown**. Note a PSNR of 38-42 dB between builds was already measured in m34/m37; this video is in that range in spirit but its PSNR was not computed here.
* Same-machine determinism holds: two fresh encodes give the identical mp4 (same SHA-256), and re-sampling gives identical pixels.

## Hashes and probes (ASUS)
* Source `008.mp4`: SHA-256 `b2bf7a47ad63091730b9aaeeeb658fac3953af501084c3a6943cdb25513d6fe5` (equals `reports/data/ff_originals_inventory.csv`), 1,037,577 bytes; h264, 640x480, 25/1 fps, 25.48 s, stream bit rate 323,130, pix_fmt yuv444p, 637 frames.
* Fresh N2 mp4: SHA-256 `782c09e0d522805857ac4f6a18510c71b9cc686f37aa46b6679e9fc6a17801f8`, 310,382 bytes; h264, 342x256, 24/1 fps, 25.5 s, 94,879 bps, yuv420p, 612 frames.
* Fresh pixel array (8x224x224x3 uint8): SHA-256 `0071f96ed1fa6db761a97564f07cddc028e0811fcb936a1583f98f368d6c2266`; per-frame means 118.401407, 118.711104, 130.189599, 121.828650, 129.005208, 120.567403, 119.289169, 117.844082.
* Stored master: file SHA-256 `6fc4a854fca09ac11e792468dc00b8332ab586485028d52165a77887f8669ecb` (587,068 bytes); pixel array SHA-256 `906ff0371f1000c435bce5a67a8d21088fef80675e16cd89968a81b02918f1a4`; per-frame means 118.052987, 118.415112, 129.831692, 121.507427, 128.677223, 120.278918, 118.985896, 117.530114.
* Versions: ffmpeg 7.1.1-essentials_build-www.gyan.dev, libavcodec 61.19.101, libx264 core 164 r3204 373697b, PyAV 18.1.0, torch 2.6.0+cu124 (CUDA 12.4, cuDNN 9.1.0), open_clip 3.3.0, numpy 2.4.6, Python 3.11.5, Windows 10.0.26200, CPU AMD Ryzen (Family 23 Model 24).

## To close the question on the Mac
Run the same script there (MPS and CPU) and compare: if the Mac's fresh encode has the pixel hash `0071f96e...2266` the gap would vanish when both score fresh encodes; if not, the encoder builds differ, and the Mac's ffmpeg/libx264 strings (recorded by `dfd.utils.provenance`) say how. Could not be determined here: the build that produced the stored master.
