/* Full English localization pack for public/painel/index.html (17 BENCH_ITEMS + 17 BENCH_PLAIN + 73 ROADMAP_ITEMS + 15 ROADMAP_PLAIN) */
window.SCAR_PANEL_I18N_EN = {
  bench: {
    sol1: {
      tag: "Solution 1 · Synthetic (Extreme Stress) + Real",
      name: "Multi-Scale Tables (SC2DSCAR v3 + .scar v6 1D)",
      plain: "Compresses tables where one row holds tiny values and another holds huge values without letting the giant values crush the small ones.",
      benchmark: "[Synthetic · Extreme Stress] 18-decade matrix [32×77] (1e-12 vs 1e+6) · [Real] Tohoku 1D & Spitzer",
      winnerLabel: "ScarCodec (Synthetic · 18-Decade Extreme Stress)",
      summary: "Under the extreme multi-decade stress test (without external pre-normalization), preserves the weak row (1.53% error) while competitors zero it out or contaminate it by 10^11×–10^14×.",
      details: {
        analogy: "Imagine storing the weight of an ant (1e-12) and an aircraft carrier (1e+6) in the same table. Competitors calibrate everything to the carrier and destroy the ant; ScarCodec equilibration calibrates every row and column separately.",
        plainWhy: "Every row receives its own double-precision scaling ruler before compression, preventing giant numbers from bleeding into tiny rows. Caveat: on regular 2D images (real Spitzer), Solution 2 (v2) outperforms v3.",
        numbers: [
          "[Synthetic · Extreme Stress] [32×77] 18-decade matrix (no external pre-normalization): ScarCodec SC2DSCAR v3 (3.67×, 0-malloc hot path) = 1.53% relative error on the 1e-12 row.",
          "ZFP 1.0.1 (3.50×): relative error of 6.39 × 10^14 (values jump to 2,176 instead of 1e-12).",
          "SPERR 0.8.5 (3.62×): relative error of 2.89 × 10^11 (wavelet bleeds 0.626 onto 1e-12).",
          "SZ3 3.4.0 (3.68×): 100% relative error (zeroes out the entire 1e-12 row).",
          "[Real] .scar v6 1D (Tohoku BHZ): VQ4 9.12× | E8 12.76×. [Real] v3 on Spitzer: 6.77× (RMSE 17.39 — behind v2 on homogeneous 2D fields)."
        ],
        why: "Bilateral FP64 Ruiz equilibration with per-row/column 2^E + FP16 scales and row-confined blocks (padded_cols) over a pre-allocated arena (zero-malloc hot path)."
      }
    },
    sol2a: {
      tag: "Solution 2A · Real (8 Datasets)",
      name: "2D Fields with Peaks & Masks (SC2DSCAR v2 · VQ4 / ADAPTIVE_D4 / E8)",
      plain: "Compresses telescope images, seismograms, and heart monitors by 8×–19× with zero bleed into empty regions and very fast random reads.",
      benchmark: "[Real] Iso-Rate (8.4×–19.6×) across 8 real tensors (Spitzer, Bolocam, ROSAT, FCRAO, NOAA, Tohoku, MIT-BIH, LIGO)",
      winnerLabel: "Pareto: ScarCodec vs ZFP fixed-rate (2D) · SZ3/SPERR on RMSE & Enc",
      summary: "ScarCodec beats ZFP 1.0.1 fixed-rate in RMSE on 7/8 datasets (1.10×–2.76×), fast O(1) random reads, and 0.0 bleed; however SZ3/SPERR achieve 1.17×–145× lower RMSE (1.40×–145× in VQ4), and with matched CPU threads ZFP decodes full arrays faster (2D: 1.0×–2.0×; 3D: up to 6.1×) and encodes 18×–170× faster.",
      details: {
        analogy: "An engineering trade-off built for 'write once, read many': opens fast and never smears empty borders, but CPU encoding is much slower today and full-array RMSE trails closed-chunk entropy coders like SZ3 and SPERR.",
        plainWhy: "Zeroed regions are isolated with an exact bitmask and sharp peaks are stored separately. In exchange for instant strip reads and zero bleed, CPU encoding is currently slow and full-array RMSE trails SZ3/SPERR.",
        numbers: [
          "Vs. ZFP 1.0.1 fixed-rate: wins RMSE on 7/8 datasets (1.10× on FCRAO up to 2.76× on NOAA v2), Top-32 peaks on 6/8 datasets (up to 9.8× on NOAA; ZFP wins Tohoku by 5.5× and FCRAO by 1.04×), and 0.0 bleed (vs. 25–41 °C in ZFP fixed-rate). Matched-thread full CPU decode (ZFP parallelized with the same C scheduler): 2D 0.53×–0.99× of ZFP (1T vs 1T) and 0.51×–0.97× (8T vs 8T); 3D 0.37×–0.57× (1T) and 0.16×–0.20× (8T).",
          "Encode (candid limitation): 1-thread ScarCodec = 5.3–11.6 MB/s (VQ4) / 23–33 MB/s (E8) vs. ZFP 412–1,018 MB/s → ZFP 18×–111× faster; at 8T vs 8T, ZFP is 47×–170× faster.",
          "ADAPTIVE_D4: reduces Spitzer RMSE from 8.3235 to 8.2727 (10.56×).",
          "Vs. SZ3 3.4.0 / SPERR 0.8.5: achieve 1.17×–145× lower full-array RMSE across all 16 VQ4+E8 cases (VQ4 floor = 1.40×; up to 145× on Tohoku SPERR), but bleed into zeros and require full-chunk decompression."
        ],
        why: "2-bit ternary scar + D4/E8 lattices + POPCNT binary zero mask for exact zeros (asymmetric Write-Once / Read-Many codec)."
      }
    },
    sol2b: {
      tag: "Solution 2B · Real (7 Datasets)",
      name: "Strict Error-Bounded (L∞) & Bit-Exact Lossless (0-ULP) Compression",
      plain: "Mathematically guarantees no sample exceeds a clinical/physical error ceiling, or reconstructs bit-for-bit with zero alteration.",
      benchmark: "[Real] Strict L∞ (Spitzer, Bolocam, ROSAT, FCRAO, NOAA, Tohoku, MIT-BIH IEC) & 0-ULP Lossless",
      winnerLabel: "Market Leads (SZ3 / SPERR / Blosc2)",
      summary: "SZ3/SPERR produce 4.7×–15.1× smaller files under tight L∞ bounds (7 datasets) and C-Blosc2 leads 0-ULP lossless (1.14×–2.11×) because they use variable-length entropy coding.",
      details: {
        analogy: "Because the format avoids variable-length entropy coding (to preserve fixed block offsets), closed-archive entropy coders squeeze significantly more bytes when partial random access is not needed.",
        plainWhy: "Deliberate design trade-off: direct block seek without neighbor dependencies and zero boundary bleed come first; when you only need the smallest closed file under a strict ceiling or lossless mode, market leaders win comfortably.",
        numbers: [
          "L∞ Spitzer (<= 12): ScarCodec 5.41× (0.0 bleed) vs. ZFP 10.38× vs. SPERR 38.29× vs. SZ3 66.35× (7.35 bleed). Across the 7 displayed datasets, SZ3/SPERR are 4.7×–15.1× smaller (the 8th dataset, ligo_clean tol=1e-20, was omitted from the main table because tol=1e-20 exceeds signal amplitude and creates artificial 220×–1,314× ratios).",
          "L∞ Tohoku (<= 5000): ScarCodec triggers RAW_BYPASS 0.9999× (128 B header) vs. SZ3 13.30× (2,461 bleed) / SPERR 15.14× (2,312 bleed).",
          "Continuous 0-ULP Lossless (8 datasets): C-Blosc2 (Zstd+Bitshuffle) 1.14×–2.11× · ZFP Reversible 0.99×–1.92× · SZR6 v2 (SCAR_ZND_FLAG_RAW_CHUNK) = 0.9997×–1.0000× bit-exact (128–188 B header overhead)."
        ],
        why: "The 8 lossless_0ulp TSV numbers come from SZR6 v2 (RAW_CHUNK); in SC2DSCAR v2/SCARNDv1/.scar v6 the equivalent anti-bloat fallback is RAW_BYPASS (as on Tohoku L∞ 0.9999×)."
      }
    },
    sol2c: {
      tag: "Solution 2C · Real (Raw FITS)",
      name: "Raw Telescope Missing-Data Immunity (POPCNT_NANMASK)",
      plain: "Preserves 100% of 'no-data' (NaN) pixels in raw astronomical FITS files without crashing or turning missing measurements into zeros.",
      benchmark: "[Real] Uncleaned raw FITS: CSO Bolocam (20,399 NaNs) & NASA Spitzer (3 NaNs)",
      winnerLabel: "Pareto: ScarCodec (Lossy O(1)) · SZ3/Blosc2 (Full/Lossless)",
      summary: "Only lossy O(1)-seekable codec preserving 100% of all 20,399 NaNs (up to 16.76×); SPERR crashes (SIGABRT) and lossy ZFP erases all NaNs, while SZ3, Blosc2, and ZFP Reversible also preserve NaNs.",
      details: {
        analogy: "When a telescope scans outside its sky footprint, it writes 'NaN' (no data). SPERR aborts immediately and lossy ZFP overwrites every NaN with fake values. ScarCodec stores a compact bitmask and restores 100% verbatim with O(1) random access.",
        plainWhy: "A binary mask records missing pixels and compresses only the finite neighbors around them. Full-chunk coders (SZ3) or lossless coders (Blosc2/ZFP Reversible ~1.1×) also preserve NaNs, without O(1) lossy seek.",
        numbers: [
          "ScarCodec (POPCNT_NANMASK): Bolocam 20,399/20,399 (100%) at VQ4 10.36× (fin_rmse = 0.0528), E8 16.00×, and E8 0-spike 16.76×; Spitzer 3/3 (100%); +0 B on NaN-free arrays.",
          "SPERR 0.8.5 (bpp=3.0): FATAL CRASH SIGABRT (-6) on both raw FITS files.",
          "ZFP 1.0.1 lossy (rate=3.0): 0/20,399 NaNs preserved (100% erased). ZFP Reversible (1.06×) and C-Blosc2 (1.20×) preserve 100% in lossless mode.",
          "SZ3 3.4.0 (abs=12.0): 20,399/20,399 preserved (60.51× without O(1) seek; note abs=12.0 is Spitzer's tolerance, yielding fin_rmse = 0.305 on Bolocam — 5.8× worse than VQ4 0.0528)."
        ],
        why: "Dedicated POPCNT_NANMASK (0x0100u) bitmask + temporary median fill from finite neighbors only to avoid wasting spikes on +qNaN."
      }
    },
    sol3: {
      tag: "Solution 3 · Real (Spitzer)",
      name: "O(1) Random Block Gather on CPU & GPU (ScarBlockViewV6 Zero-Copy)",
      plain: "Reads any 64-float horizontal strip straight from disk (CPU) or in large batches on Apple Metal GPU without decompressing the entire file.",
      benchmark: "[Real] Random 64-float latency on NASA Spitzer [513×1025] (CPU 20k seeks & Metal 4,096 batch)",
      winnerLabel: "Pareto: ScarCodec (1×64 & Metal Batch) · libzfp (4×4/4×16)",
      summary: "CPU 0.334 µs (eROSITA E8) and 0.378–0.430 µs (Spitzer E8/VQ4 — 2.60×–3.31× faster than libzfp on 1×64 strips and 5,652×–25,785× faster than full SZ3/SPERR) on 1 thread; however libzfp wins 4×4 and 4×16 square patches, and a single isolated Metal GPU block costs 210–326 µs.",
      details: {
        analogy: "For grabbing a horizontal 64-value strip on CPU or thousands of blocks in parallel on GPU, ScarCodec is blazing fast. For an isolated 4×4 square patch on CPU (requiring 4 strips vs 1 ZFP 4×4 block), libzfp is ~17×–20× faster.",
        plainWhy: "The file is laid out as fixed-offset horizontal strips, favoring row reads and large GPU batches (0.135–0.305 µs/block in 4,096-block Metal batches). For isolated 4×4 squares on CPU, ZFP's native 4×4 block geometry wins.",
        numbers: [
          "Apple Metal (multi-run median, commit eb455b7): 1 isolated block = 210–326 µs (273 µs Spitzer VQ4 — fixed dispatch/commit overhead; CPU is ~500× faster) | 4,096-block batch = 0.135 µs/block (Spitzer E8), 0.232 µs/block (eROSITA VQ4), and 0.305 µs/block (Spitzer VQ4).",
          "ScarCodec C11 mmap CPU (20k random seeks, 1T): eROSITA E8 = 0.334 µs | Spitzer E8 = 0.378 µs | Spitzer VQ4 = 0.430 µs.",
          "Pure C11 libzfp 1.0.1 (1-thread CPU): WINS 4×4 patches (0.065–0.094 µs) and 4×16 patches (0.249–0.361 µs); LOSES 1×64 strips (0.982–1.422 µs — 2.60×–3.31× slower).",
          "C-Blosc2 1×64 micro-tile: 0.782 µs (bloats to 0.91×) | full: 1,263 µs.",
          "SZ3 full: 2.43 ms (5,652× slower than VQ4 CPU) | SPERR full: 11.08 ms (25,785× slower than VQ4 CPU)."
        ],
        why: "Fixed 64-byte aligned offsets + direct mmap / MTLBuffer bytesNoCopy over 1×64 strips (excluding ZFP CUDA/OpenMP comparison)."
      }
    },
    sol4: {
      tag: "Solution 4 · Real (3D)",
      name: "3D Climate & Radio Astronomy Cubes (SCARNDv1 Spectral-Tucker)",
      plain: "Compresses 3D maps (ocean temperatures across 12 months or radio spectral cubes) by 19×–29× while querying a single geographic column in microseconds.",
      benchmark: "[Real] NOAA OISST 3D [12×180×360] & FCRAO 3D [53×105×105] (same cubes as Sol. 2A + 3D seek)",
      winnerLabel: "Pareto: ScarCodec (Zero Bleed & O(1) Strip) · SZ3/SPERR (RMSE)",
      summary: "19.2×–29.2× compression with 0.000000 °C continental bleed (vs 25–41 °C ZFP) and O(1) strip reads in 1.78–8.04 µs; SZ3/SPERR lead global RMSE and ZFP decodes the entire 3D cube 1.8×–2.7× faster (1T vs 1T) and 5.1×–6.1× faster (8T vs 8T).",
      details: {
        analogy: "On a 3D ocean temperature cube, clicking a point in the Atlantic returns all 12 months in 1.8 microseconds without inventing phantom heat over land. For decompressing the entire cube at minimum global error, SZ3 and SPERR remain ahead.",
        plainWhy: "The time/spectral axis is factored and zeroed fibers are tracked by an exact bitmask, guaranteeing 0.0 °C over land and fast single-column reads — trading away global RMSE compared to SZ3/SPERR.",
        numbers: [
          "NOAA OISST 3D (19.64× VQ4 / 29.19× E8): Ocean RMSE = 0.338 °C | Land bleed = 0.000000 °C | 12-month strip = 1.78 µs | 1T full decode = 802 MB/s (ZFP: 1,786 MB/s) | 8T = 1,555 MB/s (ZFP: 8,164 MB/s).",
          "ZFP 1.0.1 fixed-rate: Ocean RMSE = 0.933 °C (2.76× worse) and bleeds 25.0–41.0 °C onto continents, but decodes the full 3D cube much faster on CPU (see above).",
          "SZ3 / SPERR: much lower ocean RMSE (0.025–0.039 °C), but bleed 0.081–0.562 °C onto land and require full decompression.",
          "FCRAO 3D (19.17× VQ4 / 27.98× E8): RMSE = 0.1346 K (1.10× better than ZFP 0.1474 K) | 53-channel strip = 8.04 µs | ZFP leads full decode (1T: 1,161 vs. 664 MB/s; 8T: 4,973 vs. 976 MB/s) and Top-32 (0.386 vs. 0.402 K)."
        ],
        why: "Mode-0 spectral Tucker factorization + zero_fiber_u64 bitmask + partial O(k_spec) mmap decoding (no 3D ZFP seek benchmark)."
      }
    },
    sol5: {
      tag: "Solution 5 · Real (Zarr v3)",
      name: "Universal 14-Dtype Zarr v3 Codec (SZR6 v2)",
      plain: "Natively accepts 14 scientific data types — including double precision (F64), complex numbers (C64), Big-Endian integers, and in-place strided slices.",
      benchmark: "[Real] LIGO H1 float64 (20.74×), complex64 FFT (9.51×), Big-Endian int64 & strided slice",
      winnerLabel: "Pareto: ScarCodec (Native C64/I64/Strided API) · SZ3/SPERR via Cast",
      summary: "Only codec with native API support for C64, Big-Endian I64, and strided decode (beating ZFP by 2.89× on F64 and 16.1× on C64); however, after casting C64 to float32 via .view(), SZ3/SPERR achieve lower RMSE.",
      details: {
        analogy: "Radar, 5G, and radio telescopes emit complex numbers. All 3 competitors reject complex64 at the API level — though if a developer manually casts to float32 in one line, SZ3 and SPERR still achieve 2.7×–4.0× lower full-array RMSE than SZR6.",
        plainWhy: "SZR6 v2 provides first-class native support for 14 numeric dtypes (including complex64 and float64) and zero-copy strided writes, comfortably beating ZFP; for pure full-array RMSE, SZ3 and SPERR (with manual float32 casting) retain an edge.",
        numbers: [
          "complex64 FFT [256×256]: native SZR6 v2 = 9.51× (rel_rmse = 0.03057). ZFP, SZ3, and SPERR raise ValueError on their native APIs.",
          "After 1-line .view(float32) cast: ZFP degrades 16.1× (0.49243), BUT SZ3 (0.01128 — 2.71× better) and SPERR (0.00759 — 4.03× better) beat SZR6 on RMSE.",
          "float64 LIGO H1 (10^-19): SZR6 v2 = 20.74× (rel_rmse = 0.05289) — 2.89× better than ZFP (0.15286), behind SZ3 (0.04288) and SPERR (0.02822); Blosc2 is 1.19× lossless.",
          "Big-Endian int64 (INT64_MIN/MAX) & in-place ScarStrideView: 100% BIT-EXACT (RAW_CHUNK) without touching a single out-of-slice pixel."
        ],
        why: "Float64 2^E exponent extraction (F64_EXP2E + F64_PATCH) + native Re/Im planes + in-place ScarStrideView."
      }
    },
    sol6a: {
      tag: "Solution 6A · Real (Conditional)",
      name: "Fixed-Size Associative Memory (O(1) SCache — EEG & Space)",
      plain: "Retains rare faults and brain or spacecraft anomalies over time without ever increasing RAM usage.",
      benchmark: "[Real] PhysioNet 64-Ch EEG (S001R04) & NASA Space Shuttle (809 Class-5 faults)",
      winnerLabel: "Conditional Win (48-Slot Episodic vs rank-4 FD)",
      summary: "Beats Frequent Directions SVD on both with delta_bytes = 0 and avoids FD collapse on Shuttle (+0.555 vs -0.330), under a conditional protocol (48 episodic slots vs rank=4 linear sketch).",
      details: {
        analogy: "On a spacecraft bus after thousands of nominal hours, global averaging algorithms (Frequent Directions) dilute and invert a rare fault. O(1) SCache stores only surprising events in fixed slots without growing by a single byte.",
        plainWhy: "Instead of blending everything into a small rank-4 linear sketch, 48 fixed slots are reserved for surprises. Methodological caveat: on EEG the 33 tested events are defined by the online surprise threshold (>3σ), and on Shuttle calibration uses the nominal class.",
        numbers: [
          "PhysioNet 64-Ch EEG (real S001R04; R01 and R02 were verified for 19,520-frame EDF I/O only and do not feed the baseline): baseline on first 3,200 R04 frames; 33 online >3σ events with 50% sensors masked → Biorthogonal SCache = 0.9885 vs. FD = 0.9776 (0.65 µs/frame, 2.87 µs/query, delta = 0 B).",
          "NASA Space Shuttle (8 sensors, 809 Class-5 faults, Class-1 nominal calibration): Biorthogonal SCache (48 episodic slots) = +0.5554 vs. Frequent Directions (rank=4 linear sketch) = -0.3303 (catastrophic forgetting), delta = 0 B."
        ],
        why: "Equivariant Welford/EWMA surprise gate + 2^E biorthogonal dual readout over a fixed arena (zero-malloc hot path)."
      }
    },
    sol6b: {
      tag: "Solution 6B · Real + Synthetic (Microbenchmark)",
      name: "Holter Arrhythmias + On-Disk Cartridge (.uscar v2) + 0x00 Wipe",
      plain: "When fast RAM fills up, archives anomalies into on-disk cartridges, explicitly abstains ('unknown', 0x00), and overwrites a specific record in microseconds.",
      benchmark: "[Real] MIT-BIH 119 (444 PVCs) + [Synthetic · Microbenchmark] .uscar v2 RRR Drain & 0x00 Wipe (mmap RAM)",
      winnerLabel: "Pareto: FD on Dense Cos · ScarCodec/SCache on Timestamps/Disk/Wipe",
      summary: "On stationary MIT-BIH, FD leads cosine (0.9952 vs 0.9766), but only this architecture retains timestamps (7.58 µs), drains to disk (cos 1.000), and erases via 0x00 (GDPR) + CRC32 in 49.0 µs (median, RAM).",
      details: {
        analogy: "On a repetitive 30-minute heart monitor, FD reconstructs the average beat slightly better, but cannot tell when an arrhythmia occurred or selectively erase one record. The SCache + .uscar v2 stack does both.",
        plainWhy: "Separate cartridges allow querying archived events and overwriting a single entry with zeros (0x00) while preserving CRC32 integrity. Note: CRC32 is not adversarial cryptography, and 49.0 µs is measured in mapped RAM (without forced SSD fsync).",
        numbers: [
          "[Real] MIT-BIH 119 (444 .atr PVCs, dropped lead V1): FD = 0.9952 (0 timestamps) | Tsallis-1.5 SCache = 0.9766 | Biorthogonal = 0.9092 (7.58 µs/query, delta = 0 B).",
          "[Synthetic · Microbenchmark] .uscar v2 Online RRR Drain (d=16, 16 slots): evicted on-disk anomaly recall = cos 1.0000 | out-of-cone abstention = exact 0.0.",
          "[Synthetic · Microbenchmark] GDPR 0x00 Wipe (uscar_v2_wipe_gdpr_0x00 in mmap RAM, no fsync/SSD TRIM): 49.0 µs median (25 runs, IQR 2.0 µs, range 47.0–52.0 µs) with verified CRC32 integrity (CRC_OK — non-cryptographic)."
        ],
        why: "Modular mmap cartridges with Gosset E8 indexing, deterministic memset(0) overwrite + local Cholesky/dual-pole update + GF(2) CRC32."
      }
    },
    sol7: {
      tag: "Solution 7 · Real + Synthetic (Stress / Injection)",
      name: "Oblique Interference Nulling (Behrens–Scharf + Fail-Safe Branch C + Metal)",
      plain: "Removes interference far louder than the signal (such as seismic noise in gravitational waves) without erasing the true signal, with a fail-safe guard against noise blow-up.",
      benchmark: "[Real] LIGO GW150914 (H1 + L1) · [Synthetic · Stress/Injection] -60 dB RFI & Branch C Fail-Safe · CPU vs Metal on identical tensor (LIGO 256×512, rank 32)",
      winnerLabel: "Pareto: Essential Pre-Filter · SZ3/SPERR Post-Cleaning",
      summary: "Without Behrens–Scharf ALL 4 codecs fail on LIGO H1 and L1; with it all recover (SZ3/SPERR lead post-cleaning). Branch C caps gain blow-up (0% amplification) and the Metal projector runs 2.4× faster than CPU on the exact same tensor and rank.",
      details: {
        analogy: "Like stripping away a jet engine beside a whisper: without Behrens–Scharf pre-conditioning, no compressor hears the black-hole chirp in LIGO. Once cleaned, every codec works — and SZ3/SPERR lead slightly on final compression.",
        plainWhy: "The oblique filter nulls the interference subspace while preserving the signal direction. If desired signal leaks into calibration, Branch C engages a fail-safe guard preventing noise amplification (0% amplification — does not null the jammer, but prevents a 24× blow-up).",
        numbers: [
          "[Real] LIGO H1 (10.4×): Without Behrens, ALL fail (-0.015 to +0.118). With Behrens: Scar VQ4 = 0.781 vs. ZFP 0.728 vs. SPERR 0.786 vs. SZ3 0.809 (not compared against standard LIGO bandpass/whitening).",
          "[Real] LIGO L1 (10.4×): Without Behrens, ALL fail (-0.143 to +0.088). With Behrens: Scar VQ4 = 0.729 (+0.086 over ZFP 0.643) vs. SZ3 0.741 vs. SPERR 0.764.",
          "[Synthetic · Stress/Injection rank-1, known u_s] -60 dB RFI (1,000× jammer at 31.8°): Behrens P_biorth = 100.0% (cos 0.99999) vs. Orthogonal P_perp = 27.7% vs. Nita–Gary SK (1-ch post-beam) = 0.0018.",
          "[Synthetic · Extreme Stress] Branch C Fail-Safe (100× desired signal in calibration): jammer_amp_ratio = 1.0000× (0% amplification) and thermal gain = 1.00× (prevents 24.3× blow-up).",
          "Same tensor & rank (LIGO H1 [256×512], Behrens–Scharf rank 32, median of 3): C11 CPU = 4.93 ms (107 MB/s) | Apple Metal = 2.07 ms (253 MB/s) → Metal 2.38× faster, CPU×Metal cosine = 1.000000."
        ],
        why: "3-branch fail-safe bifurcation (GoldenSlice A, Behrens–Scharf B, Blind OSP C) in 2^E arithmetic; CPU and Metal measured on the identical tensor and rank."
      }
    },
    sol8: {
      tag: "Solution 8 · Real + Synthetic (Stress & Negative Control)",
      name: "Seismic DSP (STA/LTA), 2D Burgers PDE & 50k Black-Box",
      plain: "Preserves earthquake alerts (Tohoku Mw 9.1), candidly reports smooth wave limits (2D Burgers), and proves flight black-boxes that never overwrite old faults.",
      benchmark: "[Real] Tohoku STA/LTA · [Synthetic · Horizon Stress] 50,000-Frame Black-Box & [Synthetic · Negative Control] 2D Burgers PDE [256×256]",
      winnerLabel: "Pareto: SCache on 50k Black-Box · Market on 2D Burgers",
      summary: "Under the 50k horizon stress test, SCache retains 4/4 faults (cos 1.000 on 1st) vs 0/4 FIFO; on Tohoku STA/LTA ScarCodec preserves 99.69% of the profile (-65 samples); on the smooth 2D Burgers negative control, market coders win easily.",
      details: {
        analogy: "On a standard fixed-window flight recorder, a fault from days ago is overwritten by quiet cruise hours (0 of 4). O(1) SCache retains 4 of 4 with zero RAM growth. On an ultra-smooth mathematical wave with no masks, classic codecs win easily.",
        plainWhy: "ScarCodec math is designed for rare anomalies, masked boundaries, and extreme heterogeneity — not to replace wavelets and Fourier transforms on perfectly smooth fields.",
        numbers: [
          "[Synthetic · Horizon Stress] 50,000-frame Black-Box (16 ch, four 81× SNR faults): O(1) SCache retains 4/4 (1st fault early_fault_cos = 1.0000, delta = 0 B) vs. analytical Ring FIFO-512 reference = 0/4 retained.",
          "[Real] IRIS Tohoku Mw 9.1 STA/LTA (on BHZ [112×640] VQ4, standalone bench): profile correlation = 0.99687 with trigger offset peak_delta = -65 samples out of 71,680.",
          "[Synthetic · Negative Control] 2D Burgers PDE [256×256] (20 smooth steps): ScarCodec VQ4 9.39× (RMSE 0.02028) / E8 14.84× (0.06490) vs. ZFP (0.00052 / 0.00386) and SZ3/SPERR/2D rFFT (0.00000)."
        ],
        why: "Experimental transparency: cleanly separates real seismic validation from controlled synthetic stress tests and candidly exposes losses on smooth fields."
      }
    },
    speed_fair: {
      tag: "Speed · Real (8 Datasets, CPU)",
      name: "Fair CPU Speed: 1 vs 1 Thread and 8 vs 8 Threads",
      plain: "Measures full-array encode and decode speed when ScarCodec and ZFP use the exact same core count and thread scheduler.",
      benchmark: "[Real] 8 iso-rate tensors · ScarCodec 1T (shim) & 8T · C ZFP on same GCD scheduler 1T & 8T · SZ3/SPERR 1T only · median of 3, same session",
      winnerLabel: "Market Leads (ZFP on Full Encode & Full Decode)",
      summary: "With equal threads and scheduler, ZFP decodes the entire file faster across all 16 cases (2D: near-tie to 1.9× at 1T / 2.0× at 8T; 3D: up to 6.1× at 8T) and encodes 18×–170× faster. The real speed advantage is random 1×64 strip access.",
      details: {
        analogy: "An earlier comparison pitted 8 threads against 1 thread of the competitor, making it look 3–4× faster. With equal workers and the same task splitter, the competitor reads the whole book faster and writes much faster.",
        plainWhy: "The native library parallelizes across all 8 cores automatically while ZFP had been measured on 1 core. Once corrected and parallelized identically, ZFP wins full-array encode and decode. Random single-strip access remains the core strength.",
        numbers: [
          "1 vs 1 thread: 2D full decode at 0.53×–0.99× of ZFP (near-tie on Spitzer, Bolocam, and ROSAT VQ4); 3D 0.37×–0.57×. Encode: ZFP 18×–111× faster (ScarCodec 5.3–11.6 MB/s VQ4; 23–33 MB/s E8).",
          "8 vs 8 threads (C ZFP on the same GCD scheduler): 2D decode 0.51×–0.97× (ZFP up to 2.0×); 3D 0.16×–0.20× (ZFP 5.1×–6.1× faster). Encode: ZFP 47×–170× faster.",
          "1→8 thread scaling: ScarCodec decode 1.5×–4.7×, encode 1.2×–3.3×; ZFP decode 3.5×–5.3×, encode 3.7×–5.4×.",
          "Vs SZ3 and SPERR (1 thread only, since chunking degrades quality): decode 0.43×–1.00× of SZ3 and 2.0×–4.8× faster than SPERR, though across all 16 Classic v2 VQ4+E8 cases SZ3/SPERR achieve 1.17×–145× lower global RMSE at matched rate (1.40×–145× for VQ4 alone).",
          "Method: test shim interposes dispatch_apply (760 intercepted calls, identical results). ZFP split into 4-row fixed-rate strips: identical error to full-array, ratio within 0.64% (tohoku_2d/e8). An earlier 8-slab Python version favored ScarCodec (up to 1.92×) and was discarded."
        ],
        why: "SC2DSCAR v2 and SCARNDv1 parallelize rows via GCD dispatch_apply; fixed-rate ZFP encodes independent blocks, so splitting into 4-row strips under the same dispatch_apply is the fairest 8×8 benchmark possible."
      }
    },
    gpu_metal: {
      tag: "GPU · Real (Apple Metal M2)",
      name: "Apple Metal GPU Acceleration (2D/3D Encode+Decode, 14-Dtype SZR6 v2 & Oblique Projector)",
      plain: "Measures Apple Silicon integrated GPU (Apple Metal Zero-Copy) speedup across 2D/3D encode/decode, universal 14-dtype Zarr v3 unpacking, and interference nulling with zero unified-memory copies.",
      benchmark: "[Real] Live M5.6 + P4 + P5 on Apple M2 (2D/3D Encode+Decode, 14-Dtype LE/BE SZR6 v2, batch quantize & LIGO/Tiled-32 projector)",
      winnerLabel: "Pareto: Metal wins 2D Encode r=0 (E8 521 MB/s / D4 342 MB/s), 2D Decode (5.25–7.18 GB/s), SZR6 F64 (7.64 GB/s) & Tucker (8.33 GB/s) · CPU wins 1 block",
      summary: "On Apple M2 (commit eb455b7), Apple Metal Zero-Copy accelerates both 2D and 3D ENCODE and DECODE: SC2DSCAR v2 r=0 Encode in 1 command buffer at 521.1 MB/s E8 (1.43× vs 8T) and 341.6 MB/s D4 (1.98× vs 8T), 2D Decode at 5.25 GB/s E8 (1.25× vs 8T) and 7.18 GB/s D4 (1.75× vs 8T), 3D SCARNDv1 Decode 7.07–7.38 GB/s (k_spec=4), Tucker Project 8.33 GB/s, and SZR6 3D F64 7.64 GB/s; 1 isolated block still costs 210–326 µs vs 0.334–0.430 µs on CPU.",
      details: {
        analogy: "Dispatching work to a GPU is like calling a freight truck: for 1 small box, walking (CPU) is far faster; for large arrays in a single pass, the truck encodes 2D at 521 MB/s, decodes 2D at 5.25–7.18 GB/s, unpacks 3D F64 cubes at 7.64 GB/s, and projects 3D tensors at 8.33 GB/s.",
        plainWhy: "A single isolated block still pays ~210–326 µs fixed GPU dispatch overhead. With single-command-buffer Metal Zero-Copy pipelines, 9 scientific operations run accelerated on Mac — covering both compression (2D r=0/r=8 and 3D SCARNDv1 with pure uint64 0-ULP unscaling without hardware FP64) and 2D/3D decode plus all 14 SZR6 v2 Zarr v3 dtypes.",
        numbers: [
          "Live 2D Encode & Decode on Apple M2 ([1024×4096] = 16.78 MB, Paper 1 Table 5, commit eb455b7): SC2DSCAR v2 Encode r=0 E8 = 521.1 MB/s (1.43× vs 8T CPU) | Encode r=0 D4 = 341.6 MB/s (1.98× vs 8T CPU) | 2D Decode E8 = 5.25 GB/s (1.25× vs 8T CPU) | 2D Decode D4 = 7.18 GB/s (1.75× vs 8T CPU) | Batch Quantize E8 = 586.7 MB/s / D4 = 368.9 MB/s.",
          "Live 3D Decode & SZR6 on Apple M2 ([32×128×512], 1 command buffer, Table 5): SZR6 v2 3D F64 E8 = 7.64 GB/s | SCARNDv1 3D Tucker Project = 8.33 GB/s | SCARNDv1 3D Decode (k_spec=4) = 7.07 GB/s (D4) / 7.38 GB/s (E8) | SCARNDv1 3D Encode (k_spec=4) = 319 MB/s (D4) / 321 MB/s (E8) (263 / 287 MB/s at k_spec=8).",
          "Tiled-32 Oblique Projector on Apple M2: 2.79 GB/s on [64×65536] (Table 5; LIGO H1 [256×512] rank 32 = 2.07 ms vs 4.93 ms CPU = 2.38×).",
          "Metal Coverage (9 Zero-Copy APIs): O(1) gather, 2D decode, Block-64 E8/D4 batch quantize, Tiled-32 oblique projector, SCARNDv1 3D decode, SCARNDv1 3D Tucker project, 14-dtype LE/BE SZR6 v2 decode, full SC2DSCAR v2 encode, and full SCARNDv1 3D encode (20/20 adversarial gates, 0 failures) ✅."
        ],
        why: "On the P5 fast path (r=0), the entire 2D encode runs inside a single MTLCommandBuffer with zero intermediate waitUntilCompleted or host branching; synchronization happens strictly at the synchronous C-ABI return boundary."
      }
    },
    gpu_cuda: {
      tag: "GPU · Real (H100-80GB, A100 & L4)",
      name: "NVIDIA CUDA GPU Acceleration (H100 141.9 GB/s · L4 P4 44.3 GB/s · P5 Full Zero-Sync Encode)",
      plain: "Measures 100% Zero-Sync CUDA code on real NVIDIA GPUs (H100 80GB, A100, and L4), covering 2D at 141.9 GB/s, 3D SCARNDv1 & 14-dtype SZR6 v2 at 44.3 GB/s on L4, full P5 Zero-Sync 2D/3D encode, and cuZFP/nvCOMP comparisons.",
      benchmark: "[Real] Live P4 on NVIDIA L4 + M5.6 on H100 80GB + A100 vs cuZFP/nvCOMP + P5 Zero-Sync 2D/3D Encode (sm_80 LLVM IR 8/8 clean, live Colab run pending)",
      winnerLabel: "Pareto: H100 141.9 GB/s, L4 44.3 GB/s, RMSE/Bleed & 11/11 APIs (P5 Encode ready for live GPU)",
      summary: "With P5, the scientific CUDA stack completes 11/11 Zero-Sync APIs by adding full 2D encode (scar_cuda_sci2d_encode_core_async + to_buf, direct FP64 reconstruction, 17-ptr validation) and 3D encode (scar_cuda_nd_encode_to_buf with anti-underflow FP64 Gram), all verified 8/8 sm_80 LLVM IR = 0 violations + Gate 11.13 ready, alongside 141.9 GB/s 2D decode on H100 (L2-hot kernel-only, excluding PCIe) and 44.3 GB/s 3D/SZR6 on L4.",
      details: {
        analogy: "On NVIDIA GPUs, the native engines cover the full scientific lifecycle — encoding and decoding 2D images and 3D cubes, all 14 Zarr v3 dtypes, and oblique projection — with zero blocking host syncs in hot paths.",
        plainWhy: "P4 delivered live 3D and Zarr v3 on L4 (37–44 GB/s, 0 spills, 0 memcheck/racecheck errors), and P5 closes the full 2D/3D CUDA encode gap with 100% Zero-Sync design, approved independent audit, and Gate 11.13 compiled and ready for live GPU benchmarking.",
        numbers: [
          "P5 Full 2D/3D Zero-Sync CUDA Encode (audited): scar_cuda_sci2d_encode_core_async (17 validated pointers + pairwise non-overlap + direct FP64 reconstruction without d_blk64_rec) + scar_cuda_sci2d_encode_to_buf + scar_cuda_nd_encode_to_buf (3D FP64-before-scale Gram) | 8/8 TUs sm_80 LLVM IR = 0 violations | Gate 11.13 ready in test_titan_cuda.cu.",
          "Live P4 on NVIDIA L4 (sm_89, 23 GiB, kernel-only cudaEvent): SCARNDv1 3D Decode = 37.08 GB/s (D4, 81×) / 36.56 GB/s (E8, 119×) | SCARNDv1 3D Tucker Project = 44.28 GB/s | SZR6 v2 3D F64 Decode = 38.61 GB/s (D4, 90×) / 43.97 GB/s (E8, 139×) | 14/14 LE+BE dtypes 0-ULP | ptxas sm_80 = 0 B spill across 5 kernels | memcheck = 0 errors | racecheck = 0 hazards.",
          "Live M5.6 on NVIDIA H100 80GB HBM3 (sm_90, L2-hot kernel-only excluding PCIe): SC2DSCAR v2 Decode E8 = 141.90 GB/s (209× vs 1T) | Decode D4 = 140.03 GB/s | Tiled-64 FP64 Oblique Projector = 118.80 GB/s | Block-64 Quantize E8 = 31.97 GB/s | Block-64 Quantize D4 = 5.77 GB/s.",
          "Post-P5 Scientific CUDA Coverage (11 Zero-Sync APIs): O(1) gather, 2D decode, E8/D4 batch quantize, Tiled-64 FP64 oblique projector, Sym Dekker-WMMA Gram (Split-K M5.7), SCARNDv1 3D decode, SCARNDv1 3D Tucker project, 14-dtype LE/BE SZR6 v2 decode, SC2DSCAR v2 encode core async + to_buf, and SCARNDv1 3D encode to_buf ✅.",
          "Historical matched A100-40GB duel: ScarCodec beat cuZFP in RMSE on 10/12 cases (1.30×–2.56×) with 0.0 bleed and 100% NaN preservation; typed nvCOMP lossless on A100 (56/56 OK): Bitcomp <f4 = 1.14×–1.93× · ANS |u1 = 1.05×–1.64× · Zstd up to 3.28×."
        ],
        why: "Zero-Sync GPU contract: scar_scientific_cuda.cu keeps 100% of hot paths asynchronous on cudaStream_t (*_async, including scar_cuda_sci2d_encode_core_async), confining synchronization to explicit host boundaries with safe stream_dirty cleanup on error paths."
      }
    },
    modern_v3_iso: {
      tag: "Modern Era v3 · Real (9 Archives 2021–2026)",
      name: "Modern Era v3 Benchmark: JWST 2D/3D, eROSITA DR1, NOAA v2.1, Noto 40 Hz & LIGO O4a/GWTC-3",
      plain: "Pits market leaders (ZFP, SZ3, SPERR, Blosc2) head-to-head against ScarCodec on 9 of the latest public scientific archives (2021–2026) while keeping all 16 Legacy v2 archives intact as baseline.",
      benchmark: "[Real] 9/9 official SHA-256 archives (56.62 MB): JWST MIRI 2D/3D MEF, eROSITA DR1 [2100×2100], NOAA OISST v2.1 3D, Noto 2024 40 Hz, LIGO O4a GW230529 & GWTC-3 GW200129",
      winnerLabel: "Pareto: ScarCodec beats ZFP fixed-rate 8/8 in VQ4 (up to 157.2× peak) + #1 overall on Noto STA/LTA · SZ3/SPERR win full-chunk RMSE/L∞",
      summary: "In Modern Era v3 (commit eb455b7), the lead over ZFP 1.0.1 fixed-rate expanded to 8/8 datasets in VQ4 (1.40×–4.33× lower RMSE; up to 4.67× lower RMSE and 157.2× lower X-ray peak error on eROSITA DR1 E8, 54.6× on JWST PSF peak, 6.23× lower F64 LIGO O4a error, 0.000000 °C vs 40.0 °C land bleed on NOAA v2.1) and ScarCodec ranked #1 overall among all 4 tested codecs on the 40 Hz Noto 2024 STA/LTA profile (cos 0.99809, ahead of SZ3 and SPERR). On full-chunk RMSE and strict L∞ without O(1) access, SZ3 and SPERR remain superior.",
      details: {
        analogy: "The benchmark moved up from legacy archives to today's flagship observatories (James Webb, eROSITA, LIGO O4a, 2024 Noto earthquake). Against its direct fast-access rival (ZFP fixed-rate), ScarCodec wins all 8 tests — and ranks #1 overall on the 40 Hz seismic trigger.",
        plainWhy: "In modern high-resolution data (38× larger eROSITA DR1 maps and 544-channel JWST cubes), sharp peaks and masked boundaries dominate the physics. Fixed-rate ZFP suffers severe bleed (40.0 °C over Antarctica, 157.2× worse X-ray peak error, -967 sample false seismic trigger), while SZ3/SPERR remain smaller on full-chunk L∞ without O(1) seek and bleed across masks.",
        numbers: [
          "SRG/eROSITA eRASS1 DR1 [2100×2100] (38.3× ROSAT): ScarCodec VQ4 9.89× RMSE=0.00738 / Top-32=0.283 / Bleed=0.0 vs ZFP fixed-rate 0.03195 (4.33× worse) / 23.23 (82.1× worse) / 0.609; in E8 14.34×: 4.67× lower RMSE and Top-32 0.345 vs ZFP fixed-rate 54.23 (157.2× worse!) + Metal Zero-Copy Gather (0.232 µs/blk).",
          "NASA JWST MIRI F1000W 2D [295×294] (MEF SCI, 2026-04-29): VQ4 8.50× RMSE=0.474 / Top-32=1.21 / Bleed=0.0 vs ZFP fixed-rate 0.678 / 66.23 (54.6× worse on stellar PSF) / 3.75; JWST MRS 3D IFU [544×35×33] (42.59×): FOV RMSE=22.87 / Top-32=103.5 vs ZFP fixed-rate 66.41 (2.90× worse) / 1,192.7 (11.5× worse), 544-ch strip in 8.68 µs.",
          "NOAA OISST v2.1 1991–2020 3D [12×360×720] (20.96×, 4× v2 grid): Ocean RMSE=0.348 °C / Top-32=1.39 / Land Bleed=0.000000 °C (1.89 µs strip) vs ZFP fixed-rate 0.875 °C (2.51× worse) / 16.35 / 40.0 °C over Antarctica! (SZ3 0.020 °C / 0.038 °C bleed; SPERR 0.016 °C / 0.100 °C bleed).",
          "EarthScope Noto 2024 Mw 7.5 (40 Hz, STA/LTA 80/800, ~8.55×): ScarCodec VQ4 trigger=-19 / profile_cos=0.99809 (#1 OVERALL!) vs SPERR +5 / 0.99730 vs SZ3 +26 / 0.98938 vs ZFP fixed-rate -967 (-24.2 s false trigger) / 0.90099.",
          "LIGO O4a GW230529 L1 & GWTC-3 GW200129 H1/L1: ScarCodec beats ZFP fixed-rate on 6/6 cases (VQ4+E8) in RMSE (1.77×–1.91×) and Merger Cos (VQ4: 0.703 / 0.780 / 0.854 vs ZFP fixed-rate 0.660 / 0.730 / 0.818; SPERR leads post-Behrens up to 0.889), and on float64 10^-19 (20.74×) SZR6 v2 F64 rel_rmse=0.03088 beats ZFP fixed-rate F64 0.19233 by 6.23× (SZ3 F64=0.00555, SPERR F64=0.00176).",
          "Strict L∞ candor: SZ3/SPERR produce smaller files (JWST <= 5.0: 412×/342× vs ZFP 13.0× vs ScarCodec 9.17×; eROSITA <= 0.05: 132×/112× vs 9.49×; NOAA <= 0.5 °C: 77×/57× vs 4.78×), but bleed across all borders/continents (1.0–4.98 on JWST, 0.12–0.50 °C on NOAA) while ScarCodec holds 0.000000 bleed."
        ],
        why: "100% C11 fail-closed FITS 4.0 MEF parser (MEF-1..16) + sovereign D4 VQ4, Gosset E8, SCARNDv1, SZR6 v2 F64, and Behrens–Scharf operators evaluated on identical binary tensors as competitors (commit eb455b7)."
      }
    },
    modern_v3_nan: {
      tag: "Modern Era v3 · FITS MEF NaN",
      name: "Raw Modern FITS 4.0 MEF Files with NaNs (JWST 2D/3D & eROSITA DR1 — 1.93M NaNs)",
      plain: "Tests what happens when market compressors open real modern astronomical archives (James Webb and eROSITA) without stripping missing 'No-Data' (NaN) pixels first.",
      benchmark: "[Real] JWST MIRI 2D (1,469 NaNs), JWST MRS 3D (331,469 NaNs = 52.8%) & eROSITA DR1 (1,594,756 NaNs = 36.2%)",
      winnerLabel: "Pareto: ScarCodec only 100% NaN-safe lossy O(1) · SPERR crashes 3/3 · lossy ZFP erases 100%",
      summary: "Across all 3 raw modern FITS files with NaNs, SPERR 0.8.5 aborts fatally with SIGABRT (-6) on 3/3 and lossy ZFP 1.0.1 erases 100% of all 1.93 million NaNs (0% preserved). Only ScarCodec POPCNT_NANMASK preserves 100% of NaNs with O(1) random access at 12×–15× (Metal Zero-Copy 0.232 µs/blk batch / 3.31 GB/s 2D E8 decode on eROSITA); SZ3 preserves 100% at higher ratios without O(1) access.",
      details: {
        analogy: "Real James Webb and eROSITA X-ray telescope files contain millions of out-of-FOV 'NaN' pixels. SPERR immediately crashes on all 3 files; lossy ZFP erases every marker and pretends the telescope measured real flux there.",
        plainWhy: "The Classic v2 (Bolocam) result repeated at vastly larger scale in Modern Era v3: SPERR aborts with SIGABRT (-6) on all 3 files, lossy ZFP erases 100% of NaN masks (its lossless mode compresses only 1.30×–1.80×, like Blosc2 at 1.45×–2.02×). ScarCodec preserves 100% of 2D NaNs with O(1) seek and zero spikes wasted on NaN; SZ3 also preserves 100% but requires full-chunk decompression.",
        numbers: [
          "JWST MIRI F1000W 2D (1,469 NaNs = 1.69%): ScarCodec POPCNT_NANMASK 1,469/1,469 (100%) at VQ4 8.50× (fin_rmse=0.478) and E8 0-sp 15.36× | SZ3 100% (24.37×, full-chunk) | lossy ZFP 0/1,469 (0%) | ZFP rev 1.30× | Blosc2 1.45× | SPERR CRASH SIGABRT (-6).",
          "SRG/eROSITA eRASS1 DR1 (1,594,756 NaNs = 36.16%): ScarCodec POPCNT_NANMASK 1,594,756/1,594,756 (100%) at E8 0-sp 12.26× (valid_sky_rmse=0.0461) + Metal ZC Gather (0.232 µs/blk) | SZ3 100% (95.58×, full-chunk) | lossy ZFP 0/1,594,756 (0%) | ZFP rev 1.66× | Blosc2 2.01× | SPERR CRASH SIGABRT (-6).",
          "JWST MIRI MRS 3D IFU (331,469 NaNs = 52.75%): SPERR CRASH SIGABRT (-6) | lossy ZFP 0/331,469 (0%) | ZFP rev 1.80× | Blosc2 2.02× | SZ3 100% (9.37×, fin_rmse=8.05, full-chunk) | 3D ScarCodec SCARNDv1 runs with explicit FOV mask at 31.9×–42.6×."
        ],
        why: "POPCNT_NANMASK (0x0100u) in SC2DSCAR v2 excludes NaN positions prior to Ruiz normalization and spike search, guaranteeing zero wasted spikes and bit-exact +qNaN restoration under O(1) access."
      }
    },
    ai_core: {
      tag: "AI Engine · Real (Early Scale)",
      name: "Sovereign AI MoS + O(1) SCache (80GB CUDA Training · Metal & CUDA Inference)",
      plain: "Zero-Python/PyTorch native AI engine reading raw UTF-8 bytes directly, with constant O(1) context memory and post-backprop analytical learning.",
      benchmark: "[Real] 171.23 MiB Giant on NVIDIA L4 (14.17 s/step + nsys) & Apple M2 Metal (25.9 B/s, 226.8 MiB RSS) + active P1 multi-shard run",
      winnerLabel: "Consolidated Base · Needs 1B+ Scale vs Commercial LLMs",
      summary: "100% functional and zero-shock expanded up to 171.23 MiB (d=1536, M=8, E=16, SCache delta=0 B). Live M5.13 on NVIDIA L4 (24 GB) reached 14.17 s/step (2.33× faster than M5.4 on A100, loss 1.4304→1.1272, best_cap=0.9448, nsys profiled), P3 sped up Apple M2 Metal decode by 13.7× (25.9 B/s in 226.8 MiB RSS), and P1 multi-shard training is running live on Colab GPU.",
      details: {
        analogy: "The sovereign engine grew losslessly to 171 MiB, runs on a Mac in just 227 MiB total RAM (6.8× below the 1.5 GiB cap) generating 13.7× faster on Apple Metal (P3), and trained 2.33× faster on a 72 W NVIDIA L4 than the previous baseline on a 400 W A100.",
        plainWhy: "P2/M5.13 completed and measured live on NVIDIA L4 (14.17 s/step, 2.33× vs M5.4 A100, full nsys profile with former UVV bottlenecks reduced to 5.7%/0.9%), P3 on Apple Metal Zero-Copy (10.0× total, 13.7× decode at 25.9 B/s, 226.8 MiB RSS), and P1 multi-shard training (4×8 MiB TinyStoriesV2 + held-out eval) is actively running on Colab GPU.",
        numbers: [
          "[Real] Live M5.13 on NVIDIA L4 (24 GB, sm_89, CUDA 13.0, Dec 16, B=12, T=512): 14.17 s/step (2.33× vs 33.0 s/step M5.4 on A100!) | loss 1.4304 → 1.1272 (best_cap=0.9448 @step 12, 71 E8_flips, SCache_dB=0, 1,602 MiB model / 13.66 GiB peak) | nsys 4 steps: top kernels dxrot (14.1%), gemm_fwd (13.1%), cayley_adj (8.1%), wy_bwd (7.9%), UVV tile_grad down to 5.7%/0.9%.",
          "[Real] P3 Apple M2 Metal Zero-Copy on 171.23 MiB Giant (+ 29 MiB .uscar v2, commit 9262f5d): 18,099 ms → 1,805 ms total (10.03×) | decode 529 → 38.7 ms/byte (25.9 B/s, 13.7×) | prefill 1,703 → 613 ms (88.1 B/s, 2.78×) | 226.8 MiB RSS (31.3 MiB dirty, 6.8× below 1.5 GiB) | SCache = 5.18 MB (delta = 0 B) | 20/20 test_metal_phase1 gates (cos = 1.0000000).",
          "[Real] P2 / M5.13 (commit 423b72c): Parallel SCache Prep + 256T Ring/Biorth + 16×64×16 Dekker-WMMA Chunkwise WY — 111/111 test_titan_cuda, 0 sm_80 spills, memcheck + racecheck = 0 errors/hazards.",
          "[Real] TinyStories D=512 (80GB CUDA, Tsallis-1.5 loss): best checkpoint step 720 = val_cap_loss 0.0739 (from 2.925), top-1 = 65.44%, cap_recall = 99.46%; 0 E8 flips on anneal; zero-shock expansion 0.499313 == 0.499313."
        ],
        why: "Sovereign target split: heavy training 100% on CUDA, native inference on Apple Metal Zero-Copy & CUDA GPU, with no CPU/Metal/CUDA FMA parity requirement."
      }
    }
  },

  benchPlain: {
    sol1: {
      name: "Tables Mixing Giant and Tiny Numbers Together",
      benchmark: "Extreme stress test (18 orders of magnitude between rows) + real Japan earthquake & NASA telescope",
      winnerLabel: "ScarCodec wins (extreme stress)",
      summary: "The tiny row stays nearly intact (1.5% error) while market leaders wipe it out or corrupt it with massive bleed."
    },
    sol2a: {
      name: "2D Scientific Images with Bright Peaks and Empty Areas",
      benchmark: "8 real archives (NASA telescopes, oceans, heart monitors, earthquakes, and gravitational waves)",
      winnerLabel: "Pareto split: ScarCodec zero border bleed · market on global error",
      summary: "ScarCodec beats fixed-rate ZFP in accuracy on 7 of 8 archives with zero border bleed; however SZ3 and SPERR achieve lower full-file error and ZFP is faster for full encode/decode."
    },
    sol2b: {
      name: "Strict Maximum-Error or 100% Lossless Files",
      benchmark: "7 real scientific archives with hard error ceilings and bit-identical reconstruction",
      winnerLabel: "Market leads (SZ3 / SPERR / Blosc2)",
      summary: "When you only want the smallest closed file without opening random pieces, market entropy coders produce much smaller files."
    },
    sol2c: {
      name: "Missing-Data Protection in Telescopes ('No-Data' / NaN)",
      benchmark: "2 raw telescope archives (with 20,399 and 3 missing measurements)",
      winnerLabel: "Pareto split: ScarCodec only instant-access NaN-safe · SZ3/Blosc2 full-file",
      summary: "Only instant-access compressor preserving 100% of all 20,399 missing pixels; SPERR crashes and lossy ZFP erases them all."
    },
    sol3: {
      name: "Instant Slice Reads Without Opening the Whole File",
      benchmark: "Time to read 64 random values from a real NASA image (CPU and Mac GPU)",
      winnerLabel: "Pareto split: ScarCodec on strips/batches · ZFP on 4×4 squares",
      summary: "ScarCodec reads a horizontal strip in under half a microsecond (up to 25,785× faster than full SPERR); ZFP wins tiny 4×4 squares and 1 isolated block is faster on CPU than GPU."
    },
    sol4: {
      name: "3D Climate and Radio Astronomy Maps",
      benchmark: "Real 3D ocean temperature (NOAA) and space radio (FCRAO) maps",
      winnerLabel: "Pareto split: ScarCodec zero land bleed · market on full speed/error",
      summary: "Shrinks 3D maps by 19×–29× without inventing heat over continents and queries one spot in microseconds; SZ3/SPERR have lower global error and ZFP reads the full cube faster."
    },
    sol5: {
      name: "Universal Compressor for 14 Scientific Number Types",
      benchmark: "Real double-precision gravitational waves (LIGO), complex numbers, and in-memory slices",
      winnerLabel: "Pareto split: ScarCodec native API · market wins after manual cast",
      summary: "Only codec natively accepting complex numbers and 14 formats without API errors; after manual conversion, SZ3 and SPERR still reach lower full-file error."
    },
    sol6a: {
      name: "Fixed Memory for Rare Anomalies (Brain & Space)",
      benchmark: "Real 64-channel brain recording and 809 real NASA telemetry faults",
      winnerLabel: "Conditional win (rare-event memory)",
      summary: "Retains rare faults without growing RAM by a single byte and avoids the forgetting collapse seen in the classic method on NASA data."
    },
    sol6b: {
      name: "Heart Arrhythmias, Disk Cartridges & Fast Erasure",
      benchmark: "Real heart exam (444 arrhythmias) + controlled archiving and fast wipe test",
      winnerLabel: "Pareto split: market on average beat · SCache on timestamps, disk & wipe",
      summary: "On repetitive beats the classic method tracks the average slightly better, but only SCache keeps arrhythmia timestamps, saves to disk, and wipes an entry in microseconds."
    },
    sol7: {
      name: "Extreme Interference Cleaning (Gravitational Waves)",
      benchmark: "Real data from both LIGO black-hole detectors + controlled interference stress tests",
      winnerLabel: "Pareto split: Behrens–Scharf pre-filter essential · market compresses tighter after",
      summary: "Without Behrens–Scharf pre-cleaning every compressor fails on LIGO; with it all work, Branch C prevents noise blow-up, and Mac GPU runs the filter 2.4× faster."
    },
    sol8: {
      name: "Earthquake Alerts, Smooth Waves & 50k-Event Black-Box",
      benchmark: "Real Japan earthquake + controlled smooth-wave and flight-recorder simulations",
      winnerLabel: "Pareto split: SCache on black-box · market on smooth waves",
      summary: "Preserves 99.7% of the seismic alert and 4 of 4 old faults on the black-box (vs 0 of 4 on a standard ring); on perfectly smooth waves, market codecs win easily."
    },
    speed_fair: {
      name: "Fair CPU Speed (1 vs 1 and 8 vs 8 Cores)",
      benchmark: "8 real scientific files comparing ScarCodec and ZFP on identical core counts",
      winnerLabel: "Market leads (ZFP on full encode & decode)",
      summary: "On equal cores, ZFP reads the entire file faster across all 16 tests and writes much faster. The real speed win is opening one isolated strip."
    },
    gpu_metal: {
      name: "Mac GPU Acceleration (Apple Metal)",
      benchmark: "2D/3D encode/decode, 14-type Zarr v3, and LIGO cleaning on Apple M2",
      winnerLabel: "Pareto split: Metal wins large arrays (2D/3D/filter) · CPU wins 1 block",
      summary: "On large arrays on Mac, Apple Metal accelerates 2D encode (521 MB/s), 2D decode (5.25–7.18 GB/s), 3D cubes (7.64–8.33 GB/s), and LIGO cleaning (2.4×); for 1 isolated block, CPU stays ~500× faster."
    },
    gpu_cuda: {
      name: "NVIDIA GPU Acceleration (H100, L4 & A100)",
      benchmark: "H100 2D decode (141.9 GB/s), L4 3D/Zarr (44.3 GB/s), and matched A100 duel vs ZFP/nvCOMP",
      winnerLabel: "Pareto split: H100 141.9 GB/s & L4 44.3 GB/s · fidelity & clean masks",
      summary: "On H100, 2D decode reaches 141.9 GB/s (device-resident kernel) and L4 3D cubes hit 44.3 GB/s with zero memory errors; on A100 ScarCodec beat cuZFP in fidelity on 10 of 12 cases with zero bleed."
    },
    modern_v3_iso: {
      name: "Modern Telescopes & Sensors (2021–2026: JWST, eROSITA, NOAA v2.1, Noto, LIGO O4a)",
      benchmark: "9 modern public archives comparing ScarCodec against fixed-rate ZFP, SZ3, SPERR, and Blosc2",
      winnerLabel: "Pareto split: ScarCodec beats ZFP fixed-rate 8/8 + #1 Noto · SZ3/SPERR full-file",
      summary: "Across the 9 newest archives, ScarCodec beats fixed-rate ZFP on all 8 tests (up to 157× lower X-ray peak error and 0.0 °C vs 40.0 °C over Antarctica) and ranks #1 overall on the 2024 Noto seismic alert."
    },
    modern_v3_nan: {
      name: "Raw Files with Missing 'No-Data' Pixels (JWST & eROSITA — 1.93M NaNs)",
      benchmark: "3 raw modern astronomical archives with nearly 2 million missing pixels",
      winnerLabel: "Pareto split: ScarCodec only fast O(1) 100% safe · SPERR crashes 3/3 · ZFP erases",
      summary: "SPERR crashes on all 3 modern files with NaNs and lossy ZFP erases all 1.93 million markers; ScarCodec keeps 100% intact with fast O(1) access."
    },
    ai_core: {
      name: "Native AI Engine (Fixed Memory)",
      benchmark: "Early training on NVIDIA GPU and lightweight local execution on Mac (7.6 to 44.3 MB)",
      winnerLabel: "Foundation ready · needs large scale to rival commercial LLMs",
      summary: "The native engine boots, learns, and runs with zero third-party libraries and fixed memory up to 200k characters, but is still early in speed and scale relative to frontier commercial models."
    }
  },

  roadmap: {
    rm_done_v701: {
      categoryLabel: "AI, Science & Industry · Base v7.0.1",
      badge: "Completed · v7.0.1",
      title: "100% Native Stack + 8 Physics Lab Solutions + AI Engine + Tri-Role Audit",
      plain: "100% of Python/PyTorch removed from core, 8 physical solutions and AI engine certified with 70,959 tests and live published benchmarks vs ZFP, SZ3, SPERR, and C-Blosc2.",
      sectors: "C11 SIMD · Apple Metal · NVIDIA CUDA 80GB",
      proof: "70,959 assertions (0 failures), 16/16 SHA-256 (6.34 s), macOS+Linux CI",
      whyFit: "Already exists in compiled, audited production code — not slideware. Serves as the common foundation for every expansion below.",
      mathUsed: "Gosset E8 (1 bpw), D4 VQ4, 2-bit ternary scar, 2^E splitting, FWHT-64, O(1) SCache, Behrens–Scharf, .uscar v2.",
      caveat: "External adoption is still zero: needs drop-in plugins, faster CPU/GPU encoding, optional external bindings, and 1B+ scale proof on the AI engine."
    },
    rm_done_m55_m56: {
      categoryLabel: "AI, Science & GPU · Waves M5.5 & M5.6",
      badge: "Completed · M5.5 + M5.6 (Dec 14)",
      title: "H100 141.9 GB/s Scientific ScarCodec + Metal 3.32 GB/s + 171.23 MiB Giant on A100-80GB",
      plain: "Scientific codec and projector accelerated across all 3 fronts (8-wide MT CPU, Apple Metal Zero-Copy, NVIDIA H100 up to 141.9 GB/s), zero GCC 13 -Werror issues on Linux, and 171.23 MiB Giant executed on A100-80GB.",
      sectors: "C11 SIMD/MT · Apple Metal Zero-Copy · NVIDIA H100/A100 80GB",
      proof: "Independent audit passed (R9), 843/843 DRY 0 drift, 124,643 assertions, Gate 11.8 PASS on H100 (141.9 GB/s), 0 memcheck errors",
      whyFit: "Eliminates GPU scientific decode/projection bottlenecks and establishes a 100% clean GCC 13 + NVCC 13 baseline for M5.7.",
      mathUsed: "Gosset E8 O(8), 8-wide SoA D4 VQ4, zero-FTZ MslDdExp (2^-125), Tiled-64 FP64 Oblique, Dekker-WMMA IncludeLL=true (<5e-5 sm_70..120).",
      caveat: "M5.7 targets the remaining ~85% of the 171 MiB Giant step (29.58 s/step → WY d_key=768 + Cayley), narrow-Gram Split-K, and Gate 11.7 MoS_WMMA tolerance tuning."
    },
    rm_done_p2_p4: {
      categoryLabel: "AI, 3D Science & GPU · Waves P2, P4 & P3",
      badge: "Completed · P2 + P4 + P3 (Dec 15)",
      title: "P2 (SCache+WY WMMA) · P4 (3D/SZR6 Metal 8.6 GB/s & L4 44.3 GB/s) · P3 (171 MiB Giant Metal 13.7× Faster in 226.8 MiB RSS)",
      plain: "SCache+WY accelerated on Tensor Cores (P2), 3D SCARNDv1 and 14-dtype Zarr v3 ported to Metal (8.33 GB/s) and CUDA L4 (44.3 GB/s) (P4), and 171 MiB Giant Apple Metal inference sped up 13.7× on decode (25.9 B/s) in just 226.8 MiB RAM (P3).",
      sectors: "C11 SIMD · Apple Metal Zero-Copy · NVIDIA CUDA (L4/A100/H100)",
      proof: "Independent audits passed (P2 423b72c, P4 b0e80fe, P3 9262f5d), 1,065 DRY symbols 0 drift, 157,467 assertions + 20/20 Metal gates (cos=1.0000000), 0 sm_80 spills, 0 memcheck/racecheck errors",
      whyFit: "Closes 3 of the 4 core roadmap tracks (P2, P4, P3) with live measurements on Apple M2 and NVIDIA L4; leaves only long multi-shard P1 training on A100/H100.",
      mathUsed: "0-ULP Half4 E8 LUT in SRAM (exact half-integers), register rx0..rx7, Cayley s_cond_ab SRAM tile, 64-bit IEEE-754 converters, 0-FTZ MslDdExp, 16×64×16 Dekker-WMMA Chunkwise WY.",
      caveat: "Next active deliverable: P1 (long multi-shard Giant training on A100/H100)."
    },
    rm_done_p5_v3: {
      categoryLabel: "AI, Modern Physics v3 & GPU · P5 + Modern Era v3",
      badge: "Completed · P5 + v3 (Dec 16)",
      title: "P5 (Metal+CUDA 2D/3D GPU Encode) · Modern Era v3 (JWST, eROSITA, Noto, O4a) · FITS 4.0 MEF · L4 14.17 s/step",
      plain: "Full 2D/3D encode ported to Metal (521 MB/s) and Zero-Sync CUDA (P5), DRY catalog sharded into 9 files (1,146 symbols, 0 duplicates), 9 modern public archives (2021–2026) added with pure C11 FITS 4.0 MEF parser, beating fixed-rate ZFP 8/8 in Modern v3 + L4 at 14.17 s/step.",
      sectors: "C11 SIMD · Apple Metal Zero-Copy · NVIDIA CUDA (L4/T4/A100/H100)",
      proof: "Commit eb455b7, 25/25 SHA-256 (82.85 MB), 47,214 runtime assertions (20/20 gates + 1,018 static checks + MEF-1..16), ZFP fixed-rate beaten 8/8 in v3 VQ4, L4 M5.13 14.17 s/step + nsys",
      whyFit: "Validates the architecture on today's flagship instruments (JWST 2026, eROSITA DR1 2024, Noto 2024, LIGO O4a) while preserving 100% of the Legacy v2 baseline and proving 2.33× speedup on the 171 MiB Giant even on L4.",
      mathUsed: "Fail-closed FITS 4.0 MEF, POPCNT_NANMASK 1.59M NaNs, Metal uint64 0-ULP unscaling, anti-FTZ 3D Gram, fs-scaled STA/LTA (80/800), NS-BH 160–350 Hz Behrens–Scharf.",
      caveat: "P1 multi-shard training of the 171 MiB Giant is running live on Colab GPU; optional entropy coding stage for strict L∞/0-ULP remains on Horizon H1."
    },
    rm_done_paper1_zenodo: {
      categoryLabel: "Scientific Publication · Paper 1 (Zenodo)",
      badge: "Published · Dec 16 (v4.0.0)",
      title: "Paper 1 Published on Zenodo (DOI 10.5281/zenodo.25297999) + Reproducibility Suite + Launch of Editorial Series",
      plain: "Paper 1 published on Zenodo focusing 100% on scientific array compression & physics (15 pages, 53 verified references, 4 main + 4 supplementary vector figures) with a self-contained macOS/Linux reproducibility suite audited across 3 independent rounds.",
      sectors: "Zenodo · arXiv (cs.DC / astro-ph.IM) · ACM TOMS / SC / IEEE TPDS",
      proof: "DOI 10.5281/zenodo.25297999, commit eb455b7, 3 independent review rounds (Reproducibility + Hostile + Senior Editor), 25/25 SHA-256",
      whyFit: "Establishes public scientific priority with a permanent DOI and full Scope & Limitations candor, launching the initial 5-paper series (now expanded to 10 independent tracks & 4 theoretical frontiers A–D).",
      mathUsed: "SC2DSCAR v2/v3, SCARNDv1, SZR6 v2, O(1) ScarBlockViewV6, ZERO_MASK/POPCNT_NANMASK, Behrens–Scharf + Branch C, O(1) SCache.",
      caveat: "Next impact steps: arXiv submission + formal peer review (JOSS / Astronomy & Computing / ACM TOMS) and LibPressio / HDF5 / Zarr v3 plugins."
    },
    rm_done_paper0_zenodo: {
      categoryLabel: "Scientific Publication · Paper 0 (Zenodo)",
      badge: "Published · Dec 17 (v1.0.0)",
      title: "Paper 0 Published on Zenodo (DOI 10.5281/zenodo.25334547) — Mathematical Foundations & 8 Theorems",
      plain: "Paper 0 published on Zenodo formalizing the 8 unified C11 finite-precision operators (13 pages, 26 references, 4 vector figures) with closed-form proofs and 1-command reproducibility suite (make reproduce), approved 3/3 in independent review.",
      sectors: "Zenodo · arXiv (math.NA / cs.IT) · SIAM SISC / IEEE TIT",
      proof: "DOI 10.5281/zenodo.25334547, commit 9c35b04 (E8-MultiShell + √7−2 upgrades integrated in f5e5f0f), 120,225 uint64 ldexp cases (0 bit errors), 225/240 H8 Dead-Zone, 43.6× Cayley–Woodbury, 58.0× GF(2) CRC32",
      whyFit: "Establishes the unified mathematical backbone behind Papers 0.1, 1, 2, and 3, uncovering 3 new algebraic findings (H8 Dead-Zone + E8-MultiShell, Behrens–Scharf ridge convexity, and Noble-8 √7−2 fix).",
      mathUsed: "2^E Sterbenz–Dekker, Gosset E8 + 0-ULP E8-MultiShell, C5 rational surrogate, Cayley–Woodbury 2×2 Schur, Behrens–Scharf + Branch C, Tsallis-1.5 Fenchel–Young, GF(2) CRC32, and Zero-Gaussian harmonic frames.",
      caveat: "Strictly theoretical/numerical scope (zero duplication of Paper 1 observatories or Paper 0.1 streams); +0.25 bpp E8-MultiShell overhead and ~160 KiB CRC32 crossover documented in Scope & Limitations."
    },
    rm_done_paper01_zenodo: {
      categoryLabel: "Scientific Publication · Paper 0.1 (Zenodo)",
      badge: "Published · Dec 16 (v1.0.0)",
      title: "Paper 0.1 Published on Zenodo (DOI 10.5281/zenodo.25308166) — Constant-RAM O(1) Streaming Engine + .uscar v2",
      plain: "Paper 0.1 published on Zenodo detailing the native C11 constant-RAM continuous streaming engine (14 pages, 24 references, 4 vector figures) with a 1-command reproducibility suite (make reproduce), approved 3/3 in independent Cold-Eyes review.",
      sectors: "Zenodo · arXiv (cs.DB / cs.OS) · VLDB / SIGMOD / USENIX ATC",
      proof: "DOI 10.5281/zenodo.25308166, commit 0a12018, 22/22 SHA-256 (63.83 MiB), 72.1 KiB ΔRSS=0 B at T=10^7 (402.6 MiB/s), 7/12 causal AD AUROC, 18/18 .uscar v2 spillover (0.0000 -> 1.0000)",
      whyFit: "Isolates and rigorously benchmarks the O(1) SCache + mmap .uscar v2 continuous memory engine against Frequent Directions, EWMA, Reservoir Sampling, NN-Proto, and Isolation Forest across 7 public domains.",
      mathUsed: "2^E hypot-Welford, anti-DC anchoring + bidirectional relaxation, Grassmannian merge, Cholesky Biorthogonal Dual Wheel vs Tsallis-1.5, Primal/Dual Woodbury RRR, and incremental GF(2) CRC32.",
      caveat: "Linear .uscar v2 query scaling (bucket/disjoint-span scan), single-writer arena, and NVMe F_FULLFSYNC durability (2.72–4.12 ms) explicitly documented in Scope & Limitations."
    },
    rm_h1_poc_qwen3_e8: {
      categoryLabel: "AI, Public PoC & Apple Metal",
      badge: "H1 · 0–6m",
      title: "Public Qwen3-32B PoC on Gosset E8-MultiShell + Block-64 INT4 Scars on MacBook M2 Pro 16 GB",
      plain: "Compress the open Apache-2.0 Qwen3-32B checkpoint (65.52 GB BF16 / ~20 GB GGUF Q4 that cannot fit in 16 GB) down to 6.52–7.40 GB (6.08–6.89 GiB) and run it 100% offline with zero Python at ~18–21 tok/s on a 16 GB MacBook Pro M2 Pro with .uscar v2 cartridges + < 100 µs GDPR wipe.",
      sectors: "16 GB Apple Silicon, Edge/Desktop AI, Public Benchmark vs llama.cpp",
      proof: "Public scoreboard vs llama.cpp (IQ1_S/IQ1_M/IQ2_XXS/Q2_K/Q4_K_M): EN+PT PPL, 0% CJK bleed, GSM8K/HumanEval (<think> ON/OFF), tok/s, RSS (9.61 GB / 8.95 GiB at 32k ctx) & < 100 µs GDPR demo",
      whyFit: "Every Qwen3-32B dimension (5120, 8192, 1024, 25600) is an exact multiple of 1024 (zero padding in FWHT-1024 + Block-64), pairing 100% pure-CUDA Zero-STE calibration with a Zero-Copy Zero-Sync Apple Metal runner over SCARQW31 + SC2DSCAR v2.",
      mathUsed: "Gosset E8-MultiShell (1.50 bpw, 5 0-ULP dyadic shells), FWHT-1024, Cauchy–Schwarz 2^E Bilateral Equilibration, Block-64 INT4 Scars (4.25 bpw, r=32..64) + Top-16 COL_SPIKE_FP16, Block-8 LDLQ, discrete Zero-STE UVV, asymmetric K4/V2 D4 KV + FP16 sinks, .uscar v2 + encode_metal_oblique_proj_into.",
      caveat: "Full transparency: demonstrates sovereign operators on an external open checkpoint (Apache-2.0 Qwen3-32B), strictly distinct from the from-scratch MoS + SCache engine."
    },
    rm_h1_e8_multishell: {
      categoryLabel: "Math Evolutions",
      badge: "H1 · 0–6m",
      title: "Gosset E8-MultiShell (+2-Bit 0-ULP Dyadic Radial Scale per Octad) & SRAM FWHT-1024",
      plain: "Add a 2-bit 0-ULP dyadic radial multiplier per 8-weight block over the existing Gosset E8 table and expand the Hadamard rotation from 64 to 1024 elements inside the same 4 KiB SRAM buffer — eliminating 90% of radial error without changing the base crystal.",
      sectors: "LLM Weight Compression (1.5 bpw), SC2DSCAR v2 Scientific Codec, Titan Engine",
      proof: "SQNR raised from 5.09 dB (1-shell Block-64 E8) -> 5.75 dB (E8-MultiShell 1.50 bpw, >0.994 radial eff., 3.25× span) + 16× stronger incoherence with FWHT-1024 in 0 extra bytes of SRAM",
      whyFit: "Mathematical audit (Theorem 1 — H8 Dead-Zone) proved 93.75% of E8 cones (225/240) never reach the 15-vector H8 shell; 4 nonzero 0-ULP dyadic levels ({0.50, 0.8125, 1.125, 1.625}) + c_lut_e8[0x00] vacuum = 5 effective shells via SC2DSCAR v2 subflags.",
      mathUsed: "Gosset E8 c_lut_e8 (RMS=1.000 + 0x00 vacuum), 2-bit dyadic {0.50, 0.8125, 1.125, 1.625} 0-ULP in FP16, FWHT-1024 (pre-multiplied Rademacher signs in 4 KiB), Cauchy–Schwarz 2^E+FP16 Bilateral Equilibration.",
      caveat: "Adds +0.25 bpp (+0.88 GB on 28.15B params) over 1-shell E8; validate real PPL gain via direct ablation (Compact A 6.52 GB vs A+ 7.40 GB) before locking default."
    },
    rm_h1_metal_gemm_prestage: {
      categoryLabel: "Hardware & Silicon",
      badge: "H1 · 0–6m",
      title: "Metal E8+Scar GEMM Optimization: 1-TG Pre-Stage (TA/FWHT), half4 FMA & Lifting 256-TG Cap",
      plain: "Compute input transform and scar projection once per layer (instead of repeating across every threadgroup), accumulate octad dot products directly in half4, extract Zero-Sync encode_metal_oblique_proj_into, and lift the 256-threadgroup cap penalizing large vocabularies.",
      sectors: "Apple Metal Zero-Copy (Giant Titan & Qwen3-32B PoC)",
      proof: "Zero redundant TA re-reads (from 20×–256× down to 1×), active s_yacc for vocab > 65k (rows_per_tile=594 on lm_head), 1 Zero-Sync MTLCommandBuffer/tok, and ~140–150 GB/s sustained bandwidth on M2 Pro",
      whyFit: "Simultaneously speeds up the sovereign Titan engine on Apple Metal (as O and r_s grow) and the Qwen3-32B PoC runner (with QKV + GateUp/SwiGLU fusion cutting 449 -> 257 GEMMs/token).",
      mathUsed: "1-TG pre-stage (x_eq -> z_scar + x_rot in half4), Zero-Sync encode_metal_oblique_proj_into, SCAR_MSL_E8_LUT_H4_STRIDE = 3u, octad half4 FMA with Block-64 FP32 promotion.",
      caveat: "Must preserve 0-regression parity (cos = 1.0000000) across all 20/20 test_metal_phase1 gates on the sovereign MoS engine."
    },
    rm_h1_metal_mmap_windows: {
      categoryLabel: "Hardware & Silicon",
      badge: "H1 · 0–6m",
      title: "Multi-Window mmap Slicing (<= 2 GiB) in ZeroCopyMappedFile & Metal DRY Promotion (scar_metal_loader.h)",
      plain: "Split huge mapped files (> 2–4 GB) into page-aligned memory windows inside the same mmap so Apple Metal's per-buffer size limit is never exceeded.",
      sectors: "Apple Metal Zero-Copy (future Multi-GB Titans & Qwen3-32B PoC)",
      proof: "Stable Zero-Copy mapping of 6–64 GB files without buffer == nil under maxBufferLength + DRY State-2 -> State-1 promotion in scar_metal_loader.h (0 E3)",
      whyFit: "Today's 171 MiB Giant fits in 1 MTLBuffer, but any multi-GB Titan crystal or compressed model above 4–8 GiB needs <= min(maxBufferLength/2, 2 GiB) windows aligned to 16 KiB without ever splitting a tensor.",
      mathUsed: "16 KiB page-aligned MTLBuffer bytesNoCopy windows, Law-1 scar_spans64_verify_disjoint, DRY-First in scar_metal_loader.h.",
      caveat: "Window alignment must respect hardware page size (16 KiB on Apple Silicon) and ARC (@autoreleasepool) cleanup must release all windows leak-free."
    },
    rm_h1_uscar_dw_guard: {
      categoryLabel: "OS, Compilers & Languages",
      badge: "H1 · 0–6m",
      title: "Fail-Closed d_world > 4096 Guard & Harmonic Projection in k_uscar_v2_query_o1",
      plain: "Replace the silent early return in the Metal .uscar v2 shader (when dimension exceeds 4096) with an explicit host fail-closed guard and deterministic harmonic projection supporting arbitrary model widths.",
      sectors: "Multi-GB Titan Engine, .uscar v2 Cartridges & O(1) SCache",
      proof: "Zero silent return for Dw > 4096 + 5×–10× .uscar v2 cartridge RAM reduction via 5120 -> 512/1024 harmonic projection",
      whyFit: "Today's Giant has d_world = 1536 (<= 4096), but scaling Titan or attaching .uscar v2 to 5120+-dim models requires host fail-closed validation and scar_build_harmonic_unit_frame_f32 projection to prevent silent bugs and improve recall SNR.",
      mathUsed: "scar_build_harmonic_unit_frame_f32 (Zero-Gaussian), mmap + CRC32 uscar_v2_*, host fail-closed k_uscar_v2_query_o1.",
      caveat: "Must preserve 100% binary/ABI compatibility with existing .uscar v2 cartridges."
    },
    rm_hw_isa: {
      categoryLabel: "Hardware & Silicon",
      badge: "H3 · 18m+ (New Era)",
      title: "New CPU Processor Instructions (ISA: x86 AVX / ARM SVE / RISC-V Vector)",
      plain: "Introduce native processor instructions to quantize E8 blocks, run 64-point Hadamard transforms, and count POPCNT masks in a handful of cycles — without heavy multipliers.",
      sectors: "RISC-V, ARM, x86-64 Processors, Server & Laptop CPUs",
      proof: "Custom RISC-V extension (QEMU/FPGA) accelerating encode/decode 5×–15× at lower wattage",
      whyFit: "ScarCodec math trades expensive multiplications for add/sub (FWHT-64), 2^E exponent shifts, and 2–8 KB LUTs — naturally friendly to low-power silicon.",
      mathUsed: "Multiplierless FWHT-64, Conway–Sloane E8, Sterbenz–Dekker 2^E, POPCNT bitmask.",
      caveat: "Limitation: ISA standardization (Intel/ARM) takes 5–10 years; the practical path starts with open RISC-V extensions and chiplets."
    },
    rm_hw_asic: {
      categoryLabel: "Hardware & Silicon",
      badge: "H3 · 18m+ (New Era)",
      title: "Dedicated Post-Transformer Silicon (Crystalline E8 + 2-Bit + SCache FPGA / ASIC)",
      plain: "A custom chip without massive FP16/BF16 units: ternary adders, L1 SRAM E8 tables, and fixed SCache memory — targeting 10×–100× higher energy efficiency than standard GPUs.",
      sectors: "Green Datacenters, Wearables, AR Glasses, Rad-Hard Satellites",
      proof: "FPGA demonstrator / tape-out surpassing BF16 GPUs in TOPS/Watt with delta_bytes = 0",
      whyFit: "GPUs spend most of their energy hauling FP16/BF16 weights from HBM. Packing weights at 1–2 bits dramatically reduces memory traffic.",
      mathUsed: "1.000 bpw Gosset E8, 2-bit ternary scars (+1/0/-1), O(1) SCache, Cayley–Woodbury.",
      caveat: "Limitation: ASIC tape-out costs $5M–$50M+ and risks freezing math too early. Only justified after the AI engine proves 1B–7B scale quality on GPUs."
    },
    rm_hw_cxl_ram: {
      categoryLabel: "Hardware & Silicon",
      badge: "H3 · 18m+ (New Era)",
      title: "RAM / CXL Memory Controllers with Inline 256 B Block Compression (4 Cache Lines)",
      plain: "Automatically compress and decompress 64-float numeric blocks (256 bytes = 4 cache lines) at the CXL/RAM controller boundary to expand effective memory for scientific and AI workloads.",
      sectors: "DDR/HBM/CXL Controllers, HPC Servers, Memory Vendors",
      proof: "RTL/FPGA running on 4-cache-line (256 B) bursts with O(1) latency and zero worst-case bloat",
      whyFit: "Entropy coders (Zstd/SZ3) cannot sit in a memory controller because they require large windows; fixed 64-float (256 B) blocks deliver deterministic O(1) latency.",
      mathUsed: "64-float (256 B) ScarBlockViewV6, fixed-rate FWHT-64 + VQ4/E8 (no global scar), RAW_BYPASS fallback.",
      caveat: "Limitation: 64 floats occupy 256 B (4 cache lines, not 1 64 B line), requires global-scar-free mode, and must ONLY act on loss-tolerant numeric memory regions (never OS code or pointers)."
    },
    rm_hw_nvme_ssd: {
      categoryLabel: "Hardware & Silicon",
      badge: "H3 · 18m+ (New Era)",
      title: "Computational Storage in SSD / NVMe Controllers (O(1) Read & Crypto-Shred)",
      plain: "Embed O(1) block decoding inside the SSD controller to deliver pre-decoded slices straight to CPU/GPU, reducing PCIe traffic and Flash wear.",
      sectors: "Enterprise NVMe SSDs, Computational Storage, High-Density Cloud",
      proof: "PCIe bandwidth reduction + O(1) slice decoding directly inside the NVMe controller",
      whyFit: "Aligned fixed-offset mmap layouts map cleanly to partial reads on computational NVMe devices.",
      mathUsed: "Aligned mmap .scar v6 / .uscar v2, GF(2) CRC32, SZR6 v2.",
      caveat: "Limitation: NAND Flash does NOT support in-place 0x00 overwrites on 4–16 KB pages (2–64 MB erase blocks, Copy-on-Write FTL); physical SSD GDPR erasure requires per-cartridge crypto-shredding, not memset(0)."
    },
    rm_hw_gpu_npu: {
      categoryLabel: "Hardware & Silicon",
      badge: "H1 · 0–6m",
      title: "Zero-Copy GPU & NPU Kernels (CUDA, Apple Metal, Vulkan, ROCm, WebGPU)",
      plain: "Expand native shaders (Metal active; CUDA ran 4.7–7.6 GB/s on L4 and 5.0–8.6 GB/s end-to-end on A100, still behind cuZFP on A100) to AMD ROCm, Vulkan, and NPUs — accelerating both decode and heavy CPU encode.",
      sectors: "NVIDIA, Apple Silicon, AMD ROCm, Qualcomm/MediaTek NPUs, Vulkan",
      proof: "Metal GPU decode beating 8T CPU (> 1×) via persistent/zero-copy buffers + GPU encode overcoming the 5–33 MB/s 1T CPU bottleneck",
      whyFit: "GPUs excel at absorbing encode quantization/SVD search and unpacking E8/VQ4 directly into registers with zero redundant copies.",
      mathUsed: "MTLBuffer bytesNoCopy, zero-sync PTX/WMMA CUDA kernels, register-level 2-bit unpacking.",
      caveat: "Limitation: maintaining 4–5 backends (CUDA, Metal, Vulkan, ROCm) demands strict DRY discipline, and every GPU call pays fixed dispatch latency (~12–15 µs resident CUDA L4 with harness sync; ~200–225 µs synchronous Metal API)."
    },
    rm_hw_dsp_sdr: {
      categoryLabel: "Hardware & Silicon",
      badge: "H2 · 6–18m",
      title: "Antenna DSPs, Software-Defined Radio (SDR), Radars & Camera ISPs",
      plain: "Run oblique interference cleaning (Behrens–Scharf / Branch C) and complex64 compression right next to the antenna or scientific sensor before recording or transmitting.",
      sectors: "5G/6G Antennas, SDR, Radars, Scientific/Astronomical Cameras",
      proof: "Real-time directional oblique nulling (< 0.5 ms) + Branch C guard (0% amplification)",
      whyFit: "RF and scientific sensors face directional interference vastly louder than the target signal and operate natively in complex64.",
      mathUsed: "Behrens–Scharf (Branch B), fail-safe Blind OSP guard (Branch C), SZR6 complex64, 2^E arithmetic.",
      caveat: "Limitation: requires geometric calibration of the interference subspace; against isotropic full-rank white noise, no oblique projector helps."
    },
    rm_db_vector: {
      categoryLabel: "Databases",
      badge: "H1 · 0–6m",
      title: "Vector Databases & Semantic Search (RAG / ANN in Gosset E8 + Tsallis-1.5)",
      plain: "Store billions of AI search vectors at 1 bit per dimension (32× smaller than float32), querying directly off disk via mmap, abstaining on vacuum (0x00), and deleting items without rebuilding the index.",
      sectors: "Qdrant, Milvus, pgvector, Elasticsearch, Enterprise Search / RAG",
      proof: "Competitive Recall@10 at 1–2 bpw + exact 0x00 abstention + cartridge deletion without HNSW rebuild",
      whyFit: "Modern vector databases blow up RAM costs. Gosset E8 + Tsallis-1.5 provides extreme compression, clean sparse search, and surgical per-cartridge deletion.",
      mathUsed: "Gosset E8 (1 bpw), Tsallis-1.5 sparse cap, 0x00 vacuum, mmap .uscar v2 cartridges.",
      caveat: "Limitation: pure 1-bit loses fine precision on tight top rankings — the right recipe is ultra-fast E8 candidate retrieval followed by 2-bit/FP16 Top-K re-ranking."
    },
    rm_db_tsdb: {
      categoryLabel: "Databases",
      badge: "H1 · 0–6m",
      title: "Time-Series Databases & Observability (TSDB: Metrics, IoT, Telemetry)",
      plain: "Store multi-scale numeric series with microsecond point lookups and a built-in O(1) SCache rare-anomaly detector monitoring servers, factories, and sensors without RAM growth.",
      sectors: "Prometheus, ClickHouse, TimescaleDB, InfluxDB, Industrial Observability",
      proof: "< 1 µs point seek + zero-malloc O(1) SCache alerting on continuous streams",
      whyFit: "Time-series mix wildly different metric scales and suffer from forgotten rare faults — direct strengths of Solutions 1, 3, and 6.",
      mathUsed: "SC2DSCAR v3 FP64 Ruiz, O(1) ScarBlockViewV6, Biorthogonal O(1) SCache.",
      caveat: "Limitation: current CPU encode (5–33 MB/s 1T; 17–54 MB/s 8T) is slow for massive real-time ingest without GPU/batching; exact billing counters require lossless coders like Gorilla/Delta+Zstd."
    },
    rm_db_lakehouse: {
      categoryLabel: "Databases",
      badge: "H1 · 0–6m",
      title: "Data Lakes, Columnar DBs & Scientific Formats (Zarr v3, Parquet, Arrow, HDF5)",
      plain: "Plug the universal 14-dtype SZR6 v2 codec into analytics engines (DuckDB, Spark, Xarray, Polars) to read numeric slices without downloading entire files.",
      sectors: "Zarr v3, Apache Arrow/Parquet, DuckDB, Snowflake/BigQuery, HDF5/FITS",
      proof: "Official Zarr v3 / C-ABI plugin supporting 14 dtypes (incl. F64/C64) + in-place strided decode",
      whyFit: "SZR6 v2 already implements all 14 numeric dtypes, Big-Endian, and in-place strided decoding. Only drop-in connector packaging remains for 1-line adoption.",
      mathUsed: "SZR6 v2 (14 dtypes), F64_EXP2E + F64_PATCH, ScarStrideView, POPCNT_NANMASK.",
      caveat: "Limitation: text/string/UUID Parquet columns do not benefit from ScarCodec math; for cold archiving without partial reads, SZ3/SPERR produce smaller files."
    },
    rm_db_gdpr: {
      categoryLabel: "Databases",
      badge: "H1 · 0–6m",
      title: "Privacy & Fast Unlearning Layer for Regulated Databases (GDPR / LGPD)",
      plain: "Allow banks, hospitals, and AI systems to erase records or adaptations derived from a single customer in sub-millisecond time inside .uscar v2 cartridges (paired with standard disk encryption).",
      sectors: "Banks, Insurers, Hospitals (HIPAA), European/Brazilian SaaS (GDPR/LGPD)",
      proof: "uscar_v2_wipe_gdpr_0x00 < 100 µs in RAM + secure disk persistence/crypto-shredding",
      whyFit: "Today, 'unlearning' one user from a model or compact archive requires retraining or re-packing gigabytes. .uscar v2 cartridges isolate and zero slots surgically.",
      mathUsed: ".uscar v2 cartridges, 0x00 overwrite, local Cholesky/Woodbury update, GF(2) CRC32 integrity.",
      caveat: "Limitation: CRC32 is physical integrity (not cryptographic proof), knowledge baked into the immutable base crystal is untouched, and physical SSD deletion requires crypto-shredding + fsync."
    },
    rm_db_cache: {
      categoryLabel: "Databases",
      badge: "H2 · 6–18m",
      title: "Fixed-Footprint Associative In-Memory Caches (Redis-Style for Signals & Features)",
      plain: "A low-latency cache whose RAM footprint never grows by 1 byte, deciding via mathematical surprise what stays in hot RAM and what spills to on-disk cartridges.",
      sectors: "Recommender Systems, Fraud Detection, High-Frequency Telemetry",
      proof: "Perpetual delta_bytes = 0 + cos = 1.0000 disk recall + < 10 µs query latency",
      whyFit: "Standard LRU caches evict rare critical events (like a fraud pattern seen once a month). SCache retains by geometric novelty, not just recency.",
      mathUsed: "O(1) SCache, Welford/EWMA surprise filter, online RRR drainage to .uscar v2.",
      caveat: "Limitation: does not replace exact string-key caches (HTTP sessions, rendered HTML) where a plain exact LRU hash table is simpler and error-free."
    },
    rm_cloud_range: {
      categoryLabel: "Cloud & Networks",
      badge: "H1 · 0–6m",
      title: "Surgical Object Storage & CDN Reads via HTTP Range (AWS S3 / GCS / R2)",
      plain: "Instead of paying egress to download an entire scientific archive or 3D map from the cloud, the app fetches only the exact bytes of the target block via HTTP Range and renders immediately.",
      sectors: "AWS S3, Google Cloud Storage, Cloudflare R2, Geospatial, Maps, Observatories",
      proof: "95%–99.9% cloud egress reduction on partial 2D/3D cube queries",
      whyFit: "Because every block sits at a fixed offset with zero entropy dependency chain, a single HTTP Range request returns a ready-to-decode block.",
      mathUsed: "O(1) ScarBlockViewV6, SCARNDv1 O(k_spec) fiber/strip, aligned fixed offsets.",
      caveat: "Limitation: every HTTP Range call pays network RTT (20–80 ms); overly scattered uncoalesced reads can raise S3 per-GET request costs."
    },
    rm_cloud_ebpf: {
      categoryLabel: "Cloud & Networks",
      badge: "H2 · 6–18m",
      title: "Network Security, Intrusion Detection & Ultra-Fast Telemetry (DPDK / XDP / eBPF)",
      plain: "Run the O(1) SCache anomaly detector on the network data plane to spot novel DDoS attacks and anomalous traffic in microseconds with zero memory-leak risk.",
      sectors: "Cloudflare/Fastly-class Edges, L4/L7 Firewalls, SOC/SIEM, Carriers",
      proof: "0 hot-path dynamic allocations + deterministic < 1 µs/sample latency in DPDK",
      whyFit: "Critical network data paths demand strictly bounded memory, zero malloc, and predictable latency — structural guarantees of the C11 core.",
      mathUsed: "Zero-malloc O(1) SCache hot path, equivariant Welford/EWMA, integer/fixed-point variant.",
      caveat: "Limitation: pure Linux kernel eBPF forbids floating-point (FP32) — requires porting the SCache core to fixed-point/integer arithmetic or running in user-space DPDK."
    },
    rm_cloud_5g6g: {
      categoryLabel: "Cloud & Networks",
      badge: "H2 · 6–18m",
      title: "5G-Advanced / 6G Telecom (Massive MIMO) & Private Industrial Networks",
      plain: "Compress complex radio channels exchanged across hundreds of antennas and apply oblique nulling / fail-safe guards against directional interference without distorting legitimate signals.",
      sectors: "Telecom Carriers, Ericsson/Nokia/Samsung RAN, Private 5G, LEO Satellites",
      proof: "8×–10× C64 compression + GPU/FPGA Behrens–Scharf / Branch C below 0.5 ms",
      whyFit: "5G/6G base-station fronthaul moves heavy complex64 tensors under strong directional interference — a direct fit for native SZR6 C64 and oblique projection.",
      mathUsed: "Native C64 SZR6 v2, Behrens–Scharf (Branch B), Branch C guard.",
      caveat: "Limitation: telecom follows strict standards (3GPP / O-RAN) and requires GPU/FPGA acceleration for sub-millisecond encoding."
    },
    rm_cloud_serverless: {
      categoryLabel: "Cloud & Networks",
      badge: "H1 · 0–6m",
      title: "Serverless, Edge AI & Instant Cloud Cold-Start (Zero-Copy mmap)",
      plain: "Boot AI or analytics functions at the cloud edge in a few milliseconds: the container opens ready via mmap without spending seconds downloading and converting giant weights.",
      sectors: "AWS Lambda, Cloud Run, Cloudflare Workers, Edge Gateways, IoT Hubs",
      proof: "< 5 ms cold-start for D=512/1024 models (7.6–44.3 MiB) + constant RAM under load",
      whyFit: "Traditional PyTorch stacks burn seconds and gigabytes just importing libraries. The C11 binary has zero dependencies and mmaps the crystal straight into memory.",
      mathUsed: "mmap + CRC32 .sfield.scar v9 & .uscar v2 containers, zero-Python C11/Metal/CUDA runtime.",
      caveat: "Limitation: ultra-restricted serverless sandboxes lacking local mmap storage (e.g. pure V8 isolates) require ArrayBuffer/WASM loading."
    },
    rm_cloud_sat_sync: {
      categoryLabel: "Cloud & Networks",
      badge: "H2 · 6–18m",
      title: "Delta-Sync Over Satellite Links, Ships, Offshore Platforms & Remote Sites",
      plain: "Update AI models and scientific maps in places with expensive or intermittent connectivity by shipping only small scar cartridges instead of full files.",
      sectors: "Aviation, Maritime, Digital Agriculture, Remote Mining, Satellite Constellations",
      proof: "Incremental .uscar v2 cartridge update < 5% of base model size + CRC32",
      whyFit: "Mixture of Scars decouples the base crystal from incremental scars — ideal for narrowband radio/satellite updates.",
      mathUsed: "Modular .uscar v2 cartridges, 2-bit ternary scars, incremental CRC32.",
      caveat: "Limitation: if the domain shifts radically away from the base crystal, cartridges alone saturate and require a larger base update."
    },
    rm_sys_langs: {
      categoryLabel: "OS, Compilers & Languages",
      badge: "H1 · 0–6m",
      title: "Optional External C11 ABI Wrappers (Rust, Python, C++, Go, Swift, Julia, Zig)",
      plain: "Publish optional external packages calling the sovereign C11 library zero-copy so developers can use ScarCodec from their preferred language.",
      sectors: "Rust, Python/SciPy (external), C++20, Swift, Julia, Go, Zig, Java/JNI",
      proof: "Stable C11 ABI + optional zero-copy external wrappers keeping native/ 100% Python/NumPy-free",
      whyFit: "The sovereign core in native/ stays 100% C11 / Apple Metal / NVIDIA CUDA with zero dependencies; external FFI wrappers drive adoption without contaminating the core.",
      mathUsed: "C11 ABI (libscar_codec), zero-copy views (ScarBlockViewV6, ScarStrideView), SCache.",
      caveat: "Limitation: strict boundary required — Python/NumPy wrappers always live OUTSIDE native/; garbage-collected languages require careful zero-copy buffer pinning."
    },
    rm_sys_compilers: {
      categoryLabel: "OS, Compilers & Languages",
      badge: "H2 · 6–18m",
      title: "External AOT Lowering via LLVM / MLIR & Automatic Kernel Fusion",
      plain: "Use optional ahead-of-time (AOT) compilation to emit fused 2-bit scar, Hadamard-64, and 2^E kernels for new CPUs/GPUs without pulling heavy runtimes into the native core.",
      sectors: "LLVM/Clang, MLIR (external AOT tool), HPC Compilers",
      proof: "AOT codegen for AVX-512 / NEON / PTX / MSL delivering 1.5×–3× fusion speedups",
      whyFit: "Fused kernels are currently hand-written in C11, Metal, and CUDA. An external AOT generator can target new architectures by emitting pure C/PTX/MSL.",
      mathUsed: "E8/2-bit cycle algebra, FWHT-64, Cayley–Woodbury, Chunkwise WY.",
      caveat: "Limitation: must remain strictly an external AOT build tool — never pull LLVM/Triton/IREE/Python runtimes inside native/, whose core stays 100% sovereign."
    },
    rm_sys_wasm: {
      categoryLabel: "OS, Compilers & Languages",
      badge: "H1 · 0–6m",
      title: "WebAssembly (WASM SIMD) & WebGPU — Running Straight in the Browser",
      plain: "Compile the native C11 library to WebAssembly and WebGPU so any web page can open 3D NASA maps, signal filters, or a local assistant right inside the browser tab.",
      sectors: "Scientific Web Apps, Zero-Cloud Privacy SaaS, Browser 3D/Medical Viewers",
      proof: "< 250 KB .wasm bundle running O(1) decode and local D=512 inference in-browser",
      whyFit: "With zero third-party dependencies and zero hot-path malloc, C11 compiles cleanly to WASM SIMD inside the browser sandbox.",
      mathUsed: "C11 SIMD -> WASM128, Metal shaders -> WGSL/WebGPU, ArrayBuffer containers.",
      caveat: "Limitation: browsers cap per-tab memory (~2–4 GB) and restrict direct large-file disk access without modern APIs (OPFS)."
    },
    rm_sys_os_zram: {
      categoryLabel: "OS, Compilers & Languages",
      badge: "H3 · 18m+ (New Era)",
      title: "Specialized Numeric Tensor Swap (Scientific zram with HW/SIMD Acceleration)",
      plain: "Compress memory pages explicitly flagged as loss-tolerant numeric tensors, requiring hardware/SIMD encode acceleration so swap never stalls.",
      sectors: "Scientific Workstations, Linux mm (numeric madvise regions), Memory Accelerators",
      proof: "SIMD/HW-accelerated encode (< 10 µs per 4 KB page) + < 2 µs decode",
      whyFit: "A 4 KB page equals 1,024 floats = 16 aligned 64-float blocks with fast readback.",
      mathUsed: "Aligned 64-float blocks, FWHT-64 + VQ4/E8, RAW_BYPASS fallback.",
      caveat: "Heavy limitation: impractical on pure CPU today (current 5–33 MB/s/core encode takes 120–770 µs per 4 KB page and header overhead is ~3.1% on tiny pages), and must NEVER touch OS code or exact data."
    },
    rm_sys_rtos: {
      categoryLabel: "OS, Compilers & Languages",
      badge: "H2 · 6–18m",
      title: "Hard Real-Time Systems (RTOS, DO-178C Avionics, ISO 26262 Automotive)",
      plain: "Run the zero-malloc hot-path C11 engine with predictable latency inside aircraft, autonomous braking, and satellites — with zero garbage-collector pauses.",
      sectors: "Avionics, Automotive ADAS, Class-III Medical Devices, Satellites",
      proof: "MISRA-C compliance / zero hot-path malloc / proven microsecond WCET",
      whyFit: "Almost no modern AI stack passes real-time certification due to Python and dynamic heap allocation. The C11 core already runs over pre-allocated arenas with deterministic latency.",
      mathUsed: "Zero-malloc C11 core, fixed-arena O(1) SCache, CRC32, NaN/Inf fail-closed.",
      caveat: "Limitation: formal DO-178C / ISO 26262 certification requires extensive documentation, requirements traceability, and multi-year external audits."
    },
    rm_eng_games: {
      categoryLabel: "Engines, Games & Media",
      badge: "H2 · 6–18m",
      title: "Game Engines (Unreal, Unity, Godot, Bevy) — Open Worlds, Terrains & Voxels (OpenVDB)",
      plain: "Shrink massive game maps (HDR terrains, volumetric clouds, water, baked lighting) by 10×–20× with zero phantom edge steps, decoding in parallel directly in shaders.",
      sectors: "Unreal Engine 5, Unity, Godot, Bevy, AAA & Indie Studios, OpenVDB",
      proof: "C++/Shader plugin (HLSL/MSL/WGSL) cutting volume/terrain VRAM > 10× with 0.0 bleed",
      whyFit: "Modern games run out of VRAM on float32 volumes and terrains. Solutions 3+4 batch-decode on GPU with 0.0 bleed (and encoding runs offline during game build!).",
      mathUsed: "3D SCARNDv1, zero_fiber_u64 (0 bleed), Metal/CUDA/HLSL ScarBlockViewV6.",
      caveat: "Limitation: for standard RGB textures (walls/characters), hardware BC7 and ASTC formats have dedicated GPU silicon decoders and remain unbeatable."
    },
    rm_eng_3dgs: {
      categoryLabel: "Engines, Games & Media",
      badge: "H2 · 6–18m",
      title: "3D Gaussian Splatting (3DGS), VR/AR & Digital Twins",
      plain: "Stream photorealistic 3D scenes of cities, factories, or live events to lightweight VR/AR headsets by compressing multi-scale geometric attributes without losing fine detail.",
      sectors: "Apple Vision Pro, Meta Quest, Digital Twins (Omniverse), 3D Maps",
      proof: "8×–16× 3DGS/PointCloud compression with > 90 FPS GPU decoding",
      whyFit: "External third-party 3DGS scenes mix positions, scales, rotations, and spherical harmonics across disparate scales — a natural fit for Ruiz 2^E + Gosset E8 compression, while our own 3D synthesis (PointScarFlow 3D on Fibonacci S^2) is 100% Zero-Gaussian.",
      mathUsed: "External 3DGS payload compression via SC2DSCAR v3 Ruiz + Gosset E8; 100% Zero-Gaussian native synthesis via PointScarFlow 3D (Fibonacci Sphere S^2).",
      caveat: "Limitation: 3DGS is an external format (zero Gaussians in native synthesis) and still requires GPU depth radix-sorting not removed by attribute compression."
    },
    rm_eng_cae: {
      categoryLabel: "Engines, Games & Media",
      badge: "H1 · 0–6m",
      title: "Engineering & Physics Simulation Engines (CFD, FEM, CAD, Seismic, Oil & Gas)",
      plain: "Let aerospace, civil, and geophysical engineers interactively slice tens of gigabytes of masked simulation meshes without waiting minutes to open files.",
      sectors: "Ansys/OpenFOAM-class, Seismic (SEG-Y), Energy, Aerospace, Civil Engineering",
      proof: "< 10 ms interactive 3D slicing on 10+ GB cubes with 100% NaN/mask preservation",
      whyFit: "Engineering meshes contain large zero/NaN regions outside solid bodies plus sharp shocks — where ScarCodec beats ZFP on zero bleed and NaN immunity (and offline/GPU encode absorbs write cost).",
      mathUsed: "SCARNDv1, POPCNT_NANMASK, SC2DSCAR v2/v3, seismic STA/LTA.",
      caveat: "Limitation: if a simulation is 100% smooth without masks (like 2D Burgers) and destined for cold archiving, SZ3/SPERR achieve orders-of-magnitude lower error."
    },
    rm_eng_audio_dsp: {
      categoryLabel: "Engines, Games & Media",
      badge: "H2 · 6–18m",
      title: "Spatial Audio Engines, Directional Noise Cancellation & Critical Comms",
      plain: "Isolate a faint voice or target sound amid much louder directional noise (factories, helicopters, stadiums, hearing aids) without muffling the true voice.",
      sectors: "Multi-Mic ANC Headphones, Hearing Aids, Emergency Radios, Audio Engines",
      proof: "> 95% target amplitude retention under -40 to -60 dB directional interference at < 2 ms latency",
      whyFit: "Standard orthogonal filters attenuate the voice when noise arrives from a nearby angle; the Behrens–Scharf oblique projector preserves target amplitude.",
      mathUsed: "Behrens–Scharf Oblique Projector (Branch B), Blind OSP Branch C guard, Metal/C11 DSP.",
      caveat: "Limitation: requires a multi-microphone array or known noise signature; for single-mic diffuse random noise, dedicated neural denoisers still help."
    },
    rm_eng_npc_ai: {
      categoryLabel: "Engines, Games & Media",
      badge: "H2 · 6–18m",
      title: "Game NPC & Agent Engines with Local Continuous Memory (Zero Cloud)",
      plain: "Video-game characters running native AI in ~44.3 MiB on the player's GPU, remembering what you did dozens of hours ago with zero API fees and zero FPS drops.",
      sectors: "RPG / Simulation / Sandbox Games, Consoles, PCs & Mobile",
      proof: "< 50 MiB local VRAM inference + O(1) full-campaign memory + 0 cloud API calls",
      whyFit: "Conventional LLMs require 16 GB+ GPUs or per-token cloud fees. MoS + SCache fits in spare game VRAM with constant long-horizon memory.",
      mathUsed: "Crystallized MoS (.sfield.scar), O(1) SCache, per-character/save .uscar v2 cartridges.",
      caveat: "Limitation: commercial-grade rich dialogue depends on completing the 500M–7B AI scaling campaign in Horizons H1–H2."
    },
    rm_sci_paper: {
      categoryLabel: "AI, Science & Industry",
      badge: "H1 · 0–6m",
      title: "10-Paper Editorial Series (0, 0.1, 1/1b, 2a, 2b, 3, 4, 5, 6, 7) & 4 Theoretical Frontiers (A–D)",
      plain: "Papers 0 (10.5281/zenodo.25334547, evolving to v2), 0.1 (10.5281/zenodo.25308166), and 1 (10.5281/zenodo.25297999) are published on Zenodo with 3/3 CLEAN_ZERO_BUGS. Post-mathematical exploration (13 specialists, 25/25 C11 micro-experiments), the roadmap expanded to 10 non-overlapping tracks: 0 (v2), 0.1 (+v2), 1/1b, 2a (Wave 5 Titan AI), 2b (Qwen3-32B), 3 (Woodbury/AEAD/DualPH Cybersecurity), and 4 independent frontiers: Frontier A / Paper 4 (Symplectic Integrators), Frontier C / Paper 5 (Federated SCache), Frontier B / Paper 6 (Unified-Memory Hardware & 4D), and Frontier D / Paper 7 (4th Theoretical Frontier, 2-tier: concrete (α=1.5, p=3) case in Paper 0 v2 + bpb_eps/PPMI-1.5 bridge in Paper 2a; general Bregman–Tsallis (α ∈ (1,2], p ≥ 3) & Landau potential theory reserved for Paper 7).",
      sectors: "arXiv, SIAM J. Sci. Comput., IEEE TIT, JMLR, ACM TOMS, VLDB, ICML/NeurIPS, MLSys, IEEE S&P, ACM CCS, ISCA/ASPLOS",
      proof: "3 papers published on Zenodo + 25/25 isolated C11 micro-experiments + mandatory blind pre/post 3-role audit per release",
      whyFit: "Clean separation of 2a/2b and all 4 frontiers (A–D) prevents claim overlap and multiplies scientific impact while staying 100% inside the sovereign native/ codebase.",
      mathUsed: "Unified Scar Operator + 10-track Roadmap (Frontiers A–D) in paper_latex/PAPER_ROADMAP.md and completed Wave 5 in native/ROADMAP.md.",
      caveat: "Limitation: peer reviewers will also expect Linux x86/CUDA server benchmarks (already run on L4 and A100, including matched cuZFP/nvCOMP) and standard LIGO bandpass comparison."
    },
    rm_ai_scale_h1: {
      categoryLabel: "AI, Science & Industry",
      badge: "H1 · 0–6m",
      title: "80GB CUDA Post-Backprop AI Scaling Campaign (100M -> 500M+ Parameters)",
      plain: "Train the post-backprop AI (zero Python, zero BPE tokenizer, zero traditional backpropagation) on tens of gigabytes of text and code to measure its true scaling curve against Transformers.",
      sectors: "Post-Transformer Foundation AI, Edge AI, Efficient Architecture Research",
      proof: "Competitive Tsallis-1.5 Fenchel–Young loss + live validation of post-M5.3 throughput gain (~9–21 KiB/s projected over 1.29 KiB/s pre-M5.3) and > 10× further speedup",
      whyFit: "The engine already converged at D=512 on real hardware; the next step is optimizing CUDA throughput and proving scaling laws on larger corpora.",
      mathUsed: "UVV(8,16), ATLS, reversible Cayley–Woodbury, Riemannian Muon, Chunkwise WY, Tsallis-1.5.",
      caveat: "Limitation: requires sustained 80GB GPU budget and carries real scientific risk of encountering new stability/speed bottlenecks above 300M parameters."
    },
    rm_ai_scale_h2: {
      categoryLabel: "AI, Science & Industry",
      badge: "H2 · 6–18m",
      title: "Frontier Sovereign AI Scale (1B -> 7B+ Multi-GPU) & Private Enterprise Agents",
      plain: "Prove a multi-billion-parameter model trains without autograd, runs on standard laptops with constant O(1) context, and adapts via removable .uscar v2 cartridges.",
      sectors: "On-Premise Enterprise AI, Local Autonomous Agents, Digital Sovereignty",
      proof: "Public text/code/long-context benchmarks competing with matched open LLMs",
      whyFit: "Directly attacks the 3 largest LLM costs: linear KV Cache blow-up at long context, FP16 weight memory, and adaptation/unlearning cost.",
      mathUsed: "Multi-GPU CUDA MoS, 7-axis geodesic expansion, .uscar v2 RRR, Frontier Scouts.",
      caveat: "Limitation: competing with multi-billion-dollar Transformer pretraining demands surgical focus on infinite context, privacy, and cost/Watt — not brute force."
    },
    rm_sci_astro_climate: {
      categoryLabel: "AI, Science & Industry",
      badge: "H1 · 0–6m",
      title: "Astronomy, Gravitational Waves & Climate (SKA, LIGO, JWST, NOAA, ECMWF)",
      plain: "Deploy ready native solutions to observatories and climate centers dealing with petabytes of NaN-heavy images, weak signals under interference, and 3D ocean maps.",
      sectors: "LIGO/Virgo/KAGRA, SKA Radio Telescope, NASA/ESA, NOAA, Weather Centers",
      proof: "Direct FITS/HDF5/Zarr v3 integration preserving 100% NaNs + 0.0 °C bleed + LIGO pre-filter",
      whyFit: "The domain where every core differentiator is already validated on official public archives (Spitzer, Bolocam, ROSAT, FCRAO, NOAA, LIGO H1/L1).",
      mathUsed: "POPCNT_NANMASK, SCARNDv1, Behrens–Scharf, SZR6 v2 F64/C64.",
      caveat: "Limitation: scientific consortia take years to certify 30-year cold archive formats — adoption begins via interactive analysis caches."
    },
    rm_sci_health: {
      categoryLabel: "AI, Science & Industry",
      badge: "H1 · 0–6m",
      title: "Healthcare, Hospital Monitors & Bioinformatics (ICU, Holter, EEG, Cryo-EM, Genomics)",
      plain: "Portable heart and brain monitors watching patients for weeks in fixed RAM without internet, plus single-cell genetic matrix compression preserving exact biological zeros.",
      sectors: "Hospitals, Medical Wearables, Pharma, Single-Cell Genomics, Cryo-EM",
      proof: "Fixed-RAM arrhythmia/anomaly recall + zero-bleed single-cell compression",
      whyFit: "Already validated live on 64-channel EEG (PhysioNet) and real Holter ECG (MIT-BIH 444 PVCs), plus exact-zero sparse matrices.",
      mathUsed: "O(1) SCache, Tsallis-1.5, SC2DSCAR v2/v3, per-patient .uscar v2 isolation.",
      caveat: "Limitation: clinical diagnostic use requires regulatory clearance (FDA / ANVISA / CE) and strict L∞ rules (where SZ3/SPERR compress tighter without O(1) seek)."
    },
    rm_ind_finance: {
      categoryLabel: "AI, Science & Industry",
      badge: "H2 · 6–18m",
      title: "Quantitative Finance, Real-Time Fraud Detection & Risk",
      plain: "Process financial feature tables mixing cents and billions without crushing small scales, and flag novel fraud patterns in microseconds under locked RAM.",
      sectors: "Banks, Card Networks, Exchanges, Insurers, Anti-Fraud",
      proof: "< 10 µs/transaction latency in O(1) SCache + collapse-free multi-scale matrix compression",
      whyFit: "Dangerous fraud consists of rare events (high geometric surprise) amid millions of normal transactions — where episodic O(1) memory beats linear SVD.",
      mathUsed: "SC2DSCAR v3 FP64 Ruiz, O(1) SCache, .uscar v2.",
      caveat: "Limitation: never use lossy compression for account balances, ledgers, or accounting — strictly limited to risk/fraud features and quantitative research."
    },
    rm_ind_robotics: {
      categoryLabel: "AI, Science & Industry",
      badge: "H2 · 6–18m",
      title: "Autonomous Robotics, Drones & Self-Driving Vehicles (System 1 Reflex / System 2 Reasoning)",
      plain: "Equip robots with two automatic modes: microsecond reflexive control when the scene is predictable (saving battery) and deep reasoning only when surprises occur.",
      sectors: "Industrial/Humanoid Robotics, Autonomous Drones, Self-Driving Vehicles/Tractors",
      proof: "Real-time continuous control with G0/S1/S2 gating + field adaptation without forgetting (V1)",
      whyFit: "Battery and latency are robotics' hardest bottlenecks. Adaptive G0/S1/S2 dispatch + Kalman V1 nullspace avoids recomputing everything every millisecond.",
      mathUsed: "Gate G0/S1/S2, S1 Reflex Sensor, Kalman V1, PointScarFlow 3D, O(1) SCache.",
      caveat: "Limitation: physical sensors face occlusions and mechanical faults; every autonomous controller still needs physical safety redundancy independent of AI."
    },
    rm_ind_aero_defense: {
      categoryLabel: "AI, Science & Industry",
      badge: "H1 · 0–6m",
      title: "Aerospace, Perpetual Black-Boxes & Electronic Defense (Satellites, Aviation, Radar)",
      plain: "Smart black-boxes that never overwrite an old fault even after weeks of quiet flight, plus radar oblique filtering with an anti-blow-up guard under extreme jamming.",
      sectors: "Commercial/Executive Aviation, Satellites, Space Stations, Defense / EW",
      proof: "4/4 faults retained on 50k bench + Branch C guard (0% amplification under 100× calibration leak)",
      whyFit: "Validated on real NASA Space Shuttle telemetry (+0.555 vs -0.330), the 50k bench, and fail-safe Behrens–Scharf / Branch C.",
      mathUsed: "Biorthogonal O(1) SCache, Behrens–Scharf (Branch B), Blind OSP Branch C guard, CRC32 .uscar v2.",
      caveat: "Limitation: aerospace/defense qualification takes 2–5 years and requires radiation hardening (SEU/ECC); Branch C prevents noise blow-up (it does not null the jammer)."
    },
    rm_q_physics: {
      categoryLabel: "Quantum",
      badge: "H2 · 6–18m",
      title: "Quantum Physics — Complex Wavefunction Simulation (DFT / MPS / TDSE) & Cayley Integrator",
      plain: "Compress and browse giant quantum states (complex tensors with wide zero zones) and evolve Schrödinger dynamics while preserving unitary norm via Cayley.",
      sectors: "Computational Chemistry, Quantum Materials, Physics Labs (DFT/DMRG)",
      proof: "0.0-bleed C64/C128 compression + unitary norm conservation (< 1e-6) via Cayley",
      whyFit: "Wavefunctions are multi-scale complex tensors — a natural match for native C64 SZR6 and the unitary Cayley (Crank–Nicolson) transform.",
      mathUsed: "complex64/F64 SZR6 v2, 2^E Ruiz, 0-bleed SCARNDv1, unitary U(n) Cayley–Woodbury.",
      caveat: "Limitation: ultra-fine spectroscopic calculations demanding 1e-12 phase accuracy (e.g. CCSD(T)) cannot tolerate aggressive 1 bpw lossy compression."
    },
    rm_q_computer_ctrl: {
      categoryLabel: "Quantum",
      badge: "H3 · 18m+ (New Era)",
      title: "Quantum Supercomputer — Classical Control Electronics (FPGA Readout, Crosstalk & Drift)",
      plain: "Operate in the FPGA 'classical brain' surrounding the quantum chip: null crosstalk between neighboring qubits during readout and monitor drift or cosmic rays in constant RAM.",
      sectors: "Quantum Hardware Vendors (Superconducting, Trapped Ion, Neutral Atoms), Cryo-FPGAs",
      proof: "< 500 ns FPGA RTL prototype for C64 crosstalk + O(1) SCache drift detection + sparse sim (30–50 qubits)",
      whyFit: "Real quantum computers rely 95% on ultra-fast classical electronics; I/Q readout pulses are weak complex64 signals plagued by crosstalk.",
      mathUsed: "FPGA Behrens–Scharf / Branch C, SZR6 C64, deterministic O(1) SCache, sparse/MPS simulation.",
      caveat: "Limitation: requires dedicated FPGA RTL (measured CUDA call overhead on L4 is 12–15 µs, ~25× too slow for sub-µs QEC) and does NOT replace discrete MWPM/Union-Find decoders."
    },
    rm_q_qkd_aux: {
      categoryLabel: "Quantum",
      badge: "H3 · 18m+ (New Era)",
      title: "Physical Quantum Cryptography (CV-QKD & Satellite QKD) — Auxiliary Instrumentation",
      plain: "Help optical satellite quantum-key receivers strip solar/atmospheric noise and monitor statistical channel anomalies in real time (physical support, not cryptography).",
      sectors: "Satellite Quantum Comms, Optical CV-QKD Networks, Quantum Metrology",
      proof: "Optical/RF receiver SNR gain + < 1 µs channel anomaly alert",
      whyFit: "Space quantum links deal with tiny photon counts under heavy background interference — where oblique filtering and O(1) anomaly tracking add instrumentation value.",
      mathUsed: "Signal-stage Behrens–Scharf, O(1) SCache channel monitor.",
      caveat: "Limitation: never replaces quantum protocols (BB84/CV-QKD), exact key reconciliation, or cryptographic privacy amplification."
    },
    rm_math_leech: {
      categoryLabel: "Math Evolutions",
      badge: "H2 · 6–18m",
      title: "From Gosset E8 (8D) to Leech Lattice Λ24 (24D) — Sub-1 Bit per Weight (~0.75 bpw)",
      plain: "Move from optimal 8D sphere packing (E8) to the unique optimal 24D crystal (Leech Λ24), cutting core weight storage by ~25% with lower geometric distortion.",
      sectors: "Mobile/Edge AI, Billion-Scale Vector DBs, Extreme Scientific Compression",
      proof: "Λ24 quantizer (196,560 minimal vectors -> 17.58 bits / 24D = 0.733 -> 0.75 bpw in 18 bits) beating E8",
      whyFit: "Turyn's construction glues 3 copies of E8 via (a+x, b+x, a+b+x) over E8/2E8, while the Conway–Sloane / Vardy–Be'ery decoder uses the F4 hexacode H6 across 6×D4 blocks (Curtis MOG); Cohn–Kumar–Miller–Radchenko–Viazovska proved Λ24 packing optimality.",
      mathUsed: "Leech Lattice Λ24 (196,560 minimal vectors, 17.58 bits = 0.733 bpw -> 0.75 bpw), Turyn (3×E8), F4 hexacode decoding over 6×D4 (Vardy–Be'ery).",
      caveat: "Limitation: 0.5 bpw (4,096 codewords) CANNOT index the Λ24 shell; the real 1st-shell floor is 0.733 bpw (0.75 bpw packed in 18 bits) before scale/scar overhead, and 24D decoding takes more cycles than 8D."
    },
    rm_math_lie_groups: {
      categoryLabel: "Math Evolutions",
      badge: "H2 · 6–18m",
      title: "From Real SO(n) Cayley to Unitary U(n), Symplectic Sp(2n) & Clifford Spin(n)",
      plain: "Generalize reversible rotors to full physics: norm/phase-preserving complex waves (U(n)) and stable mechanical simulations with zero secular energy drift (Sp(2n)).",
      sectors: "Molecular/Protein Simulation, Quantum Physics, Electromagnetics, 3D Robotics, Aerospace",
      proof: "Reversible U(n)/Sp(2n) flow keeping energy error bounded (zero secular drift) over 100k+ steps",
      whyFit: "The same Cayley–Woodbury formula already proven in SO(n) (O(1) activation memory) generalizes to u(n) and sp(2n), and to Spin(n) for n <= 5 or via factored simple-bivector rotors in higher dimensions.",
      mathUsed: "Cayley transform on u(n), sp(2n), and factored Spin(n) rotors (simple bivectors), O(1) symplectic adjoint.",
      caveat: "Limitation: by the Ge–Marsden Theorem, Sp(2n) symplectic integrators preserve the 2-form and a shadow Hamiltonian H~ = H + O(dt^2) (not exact zero-error energy), and increase per-layer arithmetic cost."
    },
    rm_math_grassmann: {
      categoryLabel: "Math Evolutions",
      badge: "H2 · 6–18m",
      title: "Oblique Geodesic Tracker on Grassmann Manifold (Dynamic Behrens–Scharf for Moving Sources)",
      plain: "Let the anti-interference filter automatically track moving noise sources (crossing LEO satellites, drones, vehicles) without stopping to recompute full SVDs from scratch.",
      sectors: "Radio Astronomy (SKA vs LEO Constellations), Mobile Radar, 6G, EW, Audio",
      proof: "Continuous tracking of moving directional interference without full SVD recomputation",
      whyFit: "Unites two proven primitives: the Behrens–Scharf/Branch C oblique projector with geodesic Cayley rotors traveling on the Grassmann manifold Gr(k, n).",
      mathUsed: "Grassmann Gr(k, n) geodesic flow, incremental Behrens–Scharf / Branch C, O(1) SCache.",
      caveat: "Limitation: if interference rotates faster than the sampling rate or degrades into full-rank isotropic white noise, no subspace tracker can isolate it."
    },
    rm_math_ruiz_tensor: {
      categoryLabel: "Math Evolutions",
      badge: "H2 · 6–18m",
      title: "N-D Tensor Sinkhorn–Ruiz & Native 2^E + E8 Number Format (FP8 / MXFP4 Rival)",
      plain: "Extend multi-scale equilibration from 2D matrices to N-dimensional tensors and define a shared-block numeric format delivering higher accuracy per bit than FP8/MXFP4.",
      sectors: "AI Hardware Standards (OCP MX-format), Low-Precision Training, Multi-Scale Simulation",
      proof: "Convergent N-D equilibration + lower per-bit error than MXFP4/FP8 on heterogeneous tensors",
      whyFit: "MXFP4 pairs shared exponents with scalar quantization; replacing scalar quantization with E8/D4 lattices + 2^E + 2-bit scars yields immediate geometric gain.",
      mathUsed: "N-D Sinkhorn–Ruiz equilibration, Sterbenz–Dekker 2^E, E8 + 2-bit scar shared block.",
      caveat: "Limitation: displacing entrenched industry standards (IEEE/OCP MXFP4) in third-party silicon requires ecosystem alliances beyond mathematical superiority."
    },
    rm_math_tsallis_ot: {
      categoryLabel: "Math Evolutions",
      badge: "H2 · 6–18m",
      title: "Adaptive Tsallis-α Entropy + Hypersphere Optimal Transport (Zero-Gaussian Generation)",
      plain: "Dynamically tune AI focus (sharper for reflexes, broader for creativity) and generate 3D shapes, molecules, and robot motions directly on the sphere without Gaussian diffusion.",
      sectors: "Multimodal Generative AI (3D, Proteins, Robotics, Climate), Stochastic Control",
      proof: "PointScarFlow generalized to S^(d-1) generating multimodal samples in few O(1) steps",
      whyFit: "Direct evolution combining Tsallis-1.5 (zero Softmax) + 0x00 vacuum + PointScarFlow 3D + deterministic harmonic frames.",
      mathUsed: "Dynamic q-exponential / Entmax-α family, Wasserstein OT on S^(d-1), spherical flow matching.",
      caveat: "Limitation: only α = 1.5 and α = 2 admit ultra-fast closed-form thresholds; arbitrary α requires iterative solvers (Newton/bisection) raising per-step cost."
    },
    rm_math_uscar_algebra: {
      categoryLabel: "Math Evolutions",
      badge: "H1 · 0–6m",
      title: "Composable .uscar v2 Cartridge Algebra in Kalman V1 Nullspace (Plug-and-Play)",
      plain: "Plug dozens of knowledge cartridges simultaneously into one AI (e.g. Medicine + Law + Company Memory) with minimal cross-interference — and unplug any one instantly.",
      sectors: "Multi-Tenant Enterprise AI, Personal Assistants, Modular Specialist Agents",
      proof: "Simultaneous composition of N .uscar v2 cartridges with < 1% cross-interference + instant removal",
      whyFit: "The stack already has .uscar v2 cartridges, MoS routing, and Kalman V1 nullspace projection. Formalizing sum, intersection, and removal creates modular knowledge algebra.",
      mathUsed: "Orthogonal/biorthogonal Kalman V1 nullspaces, .uscar v2 composition, block Woodbury.",
      caveat: "Limitation: for fixed dimension D, mutually orthogonal subspace capacity is finite — large cartridge counts require sparse MoS routing."
    },
    rm_math_nan_algebra: {
      categoryLabel: "Math Evolutions",
      badge: "H1 · 0–6m",
      title: "Native NaN/Mask-Aware Linear Algebra (Projective POPCNT Without Fake Imputation)",
      plain: "Build inner products, transforms, and memory ops that skip missing entries automatically via POPCNT bitmasks without ever inventing fake averages or zeros where sensors dropped out.",
      sectors: "Medicine (incomplete labs), Astronomy, Recommenders, Lossy IoT Telemetry",
      proof: "C11/Metal/CUDA NaN-aware operators preserving 100% mask integrity under 50% missing data",
      whyFit: "Grows directly out of POPCNT_NANMASK (100% of 20,399 Bolocam NaNs preserved), extending it from codec storage to full linear algebra.",
      mathUsed: "Projective POPCNT bitmask, masked FWHT-64, exact renormalization over observed subspace Ω.",
      caveat: "Limitation: when > 95% of a block is missing (NaN), local statistics vanish — requiring a safe fallback to 0x00 abstention."
    },
    rm_math_photonics: {
      categoryLabel: "Math Evolutions",
      badge: "H3 · 18m+ (New Era)",
      title: "Bridge to Silicon Integrated Photonics (Unitary Cayley U(n) -> MZI Interferometers)",
      plain: "Because Cayley transport is mathematically unitary and reversible, it maps directly onto future optical chips (light through interferometers) executing rotations passively.",
      sectors: "Silicon Integrated Photonics, Post-Silicon Research, Optical Datacenters",
      proof: "Factorization of U(n) Cayley blocks into Mach–Zehnder Interferometer (MZI) meshes",
      whyFit: "Photonic chips execute unitary U(n) multiplications passively at light speed — the exact algebraic structure of reversible unitary transport.",
      mathUsed: "Unitary U(n) Cayley flow, Clements/Reck optical interferometer factorization.",
      caveat: "Realistic caveat: today's MZI photonics energy bottleneck (lasers, DAC/ADC, mW/MZI thermal phase shifters) sits 7–8 orders of magnitude above the Landauer limit, and Tsallis/E8 stages remain irreversible."
    },
    rm_neg_write_heavy: {
      categoryLabel: "Hardware & Silicon",
      badge: "Limit · Market Leads",
      title: "Write-Heavy Continuous Ingest on Pure CPU (5–33 MB/s per Core Encode)",
      plain: "The current 1-thread CPU library is designed for 'write once, read many'. For massive real-time CPU-only recording, ZFP is 18×–111× faster at 1T vs 1T (47×–170× at 8T vs 8T).",
      sectors: "CPU-only high-throughput data loggers without dedicated GPU",
      proof: "Use instead (on CPU): ZFP (412–1,018 MB/s blocked / 420–995 MB/s full) or SZ3 (512–861 MB/s); or use GPU/SIMD encode",
      whyFit: "Encoding searches low-rank scars, D4/E8 quantization, and peaks in one pass, costing 5.3–11.6 MB/s (VQ4) and 23–33 MB/s (E8) on 1 core, or 17–54 MB/s across 8 cores.",
      mathUsed: "Real Section 3D benchmark: ZFP/ScarCodec encode = 18×–111× (1T vs 1T) and 47×–170× (8T vs 8T on same scheduler).",
      caveat: "Clear rule: excellent for write-once, read-many (WORM) archives; poor today for single-CPU write-heavy ingest."
    },
    rm_neg_square_patch: {
      categoryLabel: "Engines, Games & Media",
      badge: "Limit · Market Leads",
      title: "Random Queries on Tiny Square Patches (4×4 / 8×8) on Pure CPU",
      plain: "If your CPU app reads isolated 4×4 square tiles (like a tiny 2D brush or pixel neighborhood), libzfp is ~17×–20× faster (1 ZFP 4×4 block vs 4 ScarCodec 1×64 strips).",
      sectors: "Pure-CPU interactive 2D pixel/4×4-tile editors",
      proof: "Use instead: C11 libzfp 1.0.1 (0.065–0.094 µs on 4×4 vs ~1.51–1.72 µs for 4 ScarCodec 1×64 strips)",
      whyFit: "ScarCodec blocks are 1×64 horizontal strips: reading a 4×4 square on CPU touches 4 separate strips (~1.51–1.72 µs), whereas ZFP stores native 4×4 blocks (0.065–0.094 µs).",
      mathUsed: "Real Solution 3 benchmark: libzfp 4×4 = 0.065–0.094 µs (4.3×–5.1× vs 1 1×64 strip; ~17×–20× vs 4 strips for a 4×4 square).",
      caveat: "The CPU seek advantage appears on 1×64 horizontal strips (2.60×–3.31× over libzfp) and parallel GPU batches."
    },
    rm_neg_quantum_qubits: {
      categoryLabel: "Quantum",
      badge: "Limit · Does NOT Replace",
      title: "Replacing Physical Qubits or Breaking the 2^n Full-Entanglement Exponential Barrier",
      plain: "ScarCodec math runs on classical hardware and does NOT create real quantum superposition or entanglement. It helps control electronics and sparse states, but cannot emulate a universal quantum computer.",
      sectors: "Shor's factoring, exact simulation of 100+ fully entangled qubits",
      proof: "Fundamental physics: real superposition/entanglement requires physical quantum hardware (qubits)",
      whyFit: "A maximally entangled 60-qubit state holds 2^60 dense amplitudes — no classical algorithm bypasses fundamental information-theoretic limits.",
      mathUsed: "Fundamental limits of quantum mechanics and information theory (zero classical shortcuts).",
      caveat: "Honest role: classical control electronics accelerator and sparse simulator — never a qubit replacement."
    },
    rm_neg_pqc: {
      categoryLabel: "Quantum",
      badge: "Limit · Do NOT Use",
      title: "Post-Quantum Cryptography (PQC: ML-KEM / Kyber / Dilithium) Using Gosset E8",
      plain: "Although post-quantum cryptography also uses 'lattices', it needs huge lattices impossible to decode without a secret key. Gosset E8 was chosen specifically because it decodes instantly with no secret.",
      sectors: "NIST PQC Standards (FIPS 203/204/205), Post-Quantum TLS, Digital Signatures",
      proof: "Use instead: constant-time ML-KEM (Kyber), ML-DSA (Dilithium), SLH-DSA (SPHINCS+)",
      whyFit: "Despite distant geometric kinship, the goals are exact opposites: PQC demands 512–1024D hard modular lattices (LWE/SVP); E8 is 8D and trivially solvable.",
      mathUsed: "Gosset E8 (easy O(1) decoding) ≠ LWE/Module-SVP over Z_q[X]/(X^n+1) (hard without key).",
      caveat: "Never attempt to turn E8 quantization or FWHT-64 into a post-quantum cipher — always use audited NIST PQC standards."
    },
    rm_neg_text_bin: {
      categoryLabel: "OS, Compilers & Languages",
      badge: "Limit · Do NOT Use",
      title: "Plain Text, JSON, HTML, Source Code & Executable Compression",
      plain: "ScarCodec math is NOT for compressing text documents, JSON payloads, web pages, or compiled binaries. It is built for continuous numbers, waves, sensors, and vectors.",
      sectors: "Web (HTTP), Git, Plain-Text Logs, Software Packaging (.zip/.tar)",
      proof: "Use instead: Zstd, LZ4, Brotli, or XZ (undisputed winners on discrete symbolic data)",
      whyFit: "Text and code require 100% character-exact recovery and rely on dictionary repetition (LZ77/entropy) — the opposite of continuous vector geometry.",
      mathUsed: "Incompatible by design: E8/VQ4 are lossy geometric quantizers for R^n.",
      caveat: "Golden rule: if flipping 1 bit breaks the file (HTML, code, PDF, binary), do NOT use ScarCodec."
    },
    rm_neg_lossless: {
      categoryLabel: "Databases",
      badge: "Limit · Market Leads",
      title: "100% Bit-Exact Lossless (0-ULP) Compression of Continuous Data",
      plain: "If you require bit-for-bit identical scientific numbers and the smallest possible file size, market entropy coders beat ScarCodec's RAW mode.",
      sectors: "Regulatory 0-ULP master archives, Exact sensor backups",
      proof: "Use instead: C-Blosc2 (Zstd+Bitshuffle: 1.14×–2.11×) or ZFP Reversible (up to 1.92×)",
      whyFit: "To preserve O(1) random access without neighbor dependencies, variable-length entropy coding is omitted; all 8 lossless_0ulp tests (SZR6 v2 RAW_CHUNK; RAW_BYPASS in SC2DSCAR/SCARNDv1) sit at 0.9997×–1.0000× (128–188 B header only).",
      mathUsed: "Real Solution 2B benchmark: SZR6 v2 RAW_CHUNK (lossless_0ulp) = 0.9997×–1.0000× vs. C-Blosc2 = 1.14×–2.11×.",
      caveat: "Choose 0-ULP mode only when you need to mix lossless and lossy blocks inside the same fixed-offset O(1) mmap container."
    },
    rm_neg_cold_linf: {
      categoryLabel: "Cloud & Networks",
      badge: "Limit · Market Leads",
      title: "Cold Archiving ('Write Today, Read Whole File in 5 Years') Under Strict L∞",
      plain: "For tape or cold cloud storage (Glacier) where you never open isolated pieces and tolerate zero-border bleed, SZ3 and SPERR produce 4.7×–15.1× smaller files (across the 7 Table-3B archives).",
      sectors: "AWS Glacier, LTO Tape, Passive HPC Archival Repositories",
      proof: "Use instead: SZ3 3.4.0 (up to 66× on Spitzer L∞) or SPERR 0.8.5 (up to 38×, if NaN-free)",
      whyFit: "The native format trades compression ratio (4.7×–15.1× larger under strict L∞ across the 7 displayed archives) for O(1) seek and zero bleed. If you do not need O(1) seek, you pay for a capability you will not use.",
      mathUsed: "Real Solution 2B benchmark: Spitzer L∞ <= 12 -> ScarCodec 5.41× vs. SPERR 38.29× vs. SZ3 66.35×; MIT-BIH 1.30× vs. 18.84×.",
      caveat: "Note: if the cold archive contains raw NaNs (like Bolocam), avoid SPERR (aborts with SIGABRT) and choose SZ3 or the native stack."
    },
    rm_neg_smooth_pde: {
      categoryLabel: "Engines, Games & Media",
      badge: "Limit · Market Leads",
      title: "Perfectly Smooth Mask-Free, Peak-Free Simulations (e.g. Smooth 2D Burgers)",
      plain: "When data is a super-smooth mathematical wave with no holes, no masked continents, and no abrupt scale jumps, classical transforms (wavelets, Fourier, predictors) achieve much lower error.",
      sectors: "Smooth academic PDEs, homogeneous continuous fields without masked geometry",
      proof: "Use instead: SZ3, SPERR, or 2D rFFT (RMSE 0.00000 vs 0.02028 on 2D Burgers)",
      whyFit: "E8 + scars + POPCNT masks are built for messy real-world data (borders, NaNs, shocks, 18 decades). On perfectly polished surfaces, polynomials and wavelets shine brighter.",
      mathUsed: "Real Solution 8 benchmark: 2D Burgers VQ4 = 0.02028 vs. ZFP 0.00052 vs. SZ3/SPERR/rFFT 0.00000.",
      caveat: "Full candor: never pitch ScarCodec as 'best RMSE on smooth homogeneous fields'."
    },
    rm_neg_oltp: {
      categoryLabel: "Databases",
      badge: "Limit · Do NOT Use",
      title: "Relational Transactional Databases (OLTP: Bank Balances, Inventory, Invoices)",
      plain: "Never use lossy compression (E8/VQ4) or associative memory to store customer bank balances, e-commerce orders, or database primary keys.",
      sectors: "Core Banking, ERP, Transactional E-Commerce, Accounting, Registries",
      proof: "Use instead: PostgreSQL, Spanner, AlloyDB, SQLite with exact ACID",
      whyFit: "A 0.01% error in ocean temperature is harmless; in a bank balance or foreign key it is catastrophic.",
      mathUsed: "ACID/OLTP requires bit-exact discrete integrity and relational transactions.",
      caveat: "Use the native stack ONLY alongside OLTP (for vector search, fraud features, or time-series), never in place of transactional tables."
    },
    rm_neg_crypto: {
      categoryLabel: "OS, Compilers & Languages",
      badge: "Limit · Do NOT Use",
      title: "Security Cryptography, Password Vaults, Blockchain & Digital Signatures",
      plain: "CRC32 detects accidental file corruption and 0x00 wipe zeroes RAM — neither is adversarial cryptography protecting secrets from attackers.",
      sectors: "TLS/HTTPS, Key Management, Passwords, Crypto Wallets, Authentication",
      proof: "Use instead: AES-256-GCM, ChaCha20-Poly1305, SHA-256, Argon2, Ed25519 / ML-KEM",
      whyFit: "CRC32 is linear over GF(2) and trivially forgeable by an intentional attacker; it exists strictly to detect physical disk/network bit-flips at hardware speed.",
      mathUsed: "CRC32 (physical error check) ≠ adversarially secure cryptographic MAC/AEAD.",
      caveat: "For adversarial security, always wrap .scar / .uscar v2 containers in standard cryptography (TLS in transit, AES-GCM at rest)."
    },
    rm_neg_media_consumer: {
      categoryLabel: "Engines, Games & Media",
      badge: "Limit · Does NOT Replace",
      title: "Consumer Photos, Video Streaming (Netflix/YouTube) & Commercial Music (Spotify)",
      plain: "The native stack does NOT replace JPEG, AV1, H.265, MP3, or Opus. Entertainment codecs exploit human visual/auditory perception to compress 50×–200× tighter.",
      sectors: "Video Streaming, Social Media, Smartphone Cameras (JPG/HEIC), Music",
      proof: "Use instead: AV1 / HEVC (video), JPEG XL / WebP / BC7 (images), Opus / AAC (audio)",
      whyFit: "Perceptual codecs discard frequencies/colors humans miss and predict inter-frame motion; ScarCodec preserves objective physical fidelity.",
      mathUsed: "Physical L2/cosine/zero-bleed metric ≠ human psychoacoustic/psychovisual model.",
      caveat: "Positive exception: scientific/medical float32/float64 HDR imagery (telescopes, MRI, radar) where AV1/JPEG are forbidden — there ScarCodec shines."
    },
    rm_neg_stationary_fd: {
      categoryLabel: "AI, Science & Industry",
      badge: "Limit · Known Boundary",
      title: "Dense Stationary Streams Where Only the Average Subspace Matters (No Timestamps/Wipe)",
      plain: "When a signal never shifts abruptly and you do not need exact anomaly timestamps or selective erasure, classic incremental SVD (Frequent Directions) reaches slightly higher cosine.",
      sectors: "Pure stationary PCA without temporal audit trails or selective unlearning",
      proof: "Use instead: Frequent Directions SVD (0.9952 vs 0.9766 on stationary MIT-BIH 119)",
      whyFit: "On MIT-BIH (repetitive beats across 30 minutes), global covariance wins average reconstruction, though it loses all timestamps and collapses on rare faults (NASA Shuttle).",
      mathUsed: "Real Solution 6B benchmark: FD = 0.9952 (0 timestamps) vs. Tsallis-1.5 SCache = 0.9766.",
      caveat: "Whenever timestamps, disk spillover (.uscar v2), 0x00 abstention, or rare-fault retention matter, the native stack wins back."
    },
    rm_neg_llm_frontier_today: {
      categoryLabel: "AI, Science & Industry",
      badge: "Limit · Not Proven Yet",
      title: "Replacing Commercial Frontier LLMs (70B–1T+) in Production TODAY",
      plain: "Although the post-backprop AI engine genuinely runs on 80GB CUDA and Apple Metal, it has NOT yet been trained or validated at billion/trillion-parameter scale to rival GPT/Gemini/Claude today.",
      sectors: "Frontier generalist chatbots, immediate production complex software generation",
      proof: "Use today: established LLMs; track H1–H2 scaling milestones (500M -> 7B+)",
      whyFit: "Honest engineering separates a bench-validated engine (current D=512/1024 state) from a foundation model trained on trillions of tokens.",
      mathUsed: "Proving UVV(8,16) + Cayley–Woodbury + MoS scaling laws beyond 1B is the next major milestone.",
      caveat: "Real risk: discovering new stability phenomena and needing 10×–30× faster CUDA training as depth and width scale."
    },
    rm_neg_tiny_mcu: {
      categoryLabel: "Hardware & Silicon",
      badge: "Limit · Impractical Today",
      title: "Ultra-Cheap 8-Bit Microcontrollers with 2 KB RAM (Arduino Uno / $0.20 Sensors)",
      plain: "Even though far lighter than GPUs and PyTorch, the native library still needs LUT256 tables, aligned buffers, and tens of kilobytes of RAM — it will not fit in tiny 8-bit chips.",
      sectors: "BLE keyfobs, disposable 8-bit home sensors (AVR/PIC/8051)",
      proof: "Use instead: bare-metal 8-bit firmware; native stack starts at 32-bit ARM Cortex-M4 / RISC-V",
      whyFit: "64-float blocks (256 B) + D4/E8 tables + SCache state comfortably require >= 64–256 KB SRAM and 32-bit arithmetic.",
      mathUsed: "Practical minimum: 32-bit CPU + >= 64 KB SRAM (ideally with NEON/RVV SIMD).",
      caveat: "In Horizon H3 a custom ASIC/FPGA micro-block can shrink area further, but in C11 software the floor is 32-bit."
    },
    rm_neg_general_lang: {
      categoryLabel: "OS, Compilers & Languages",
      badge: "Limit · Out of Scope",
      title: "Inventing a New General-Purpose Programming Language (Replacing Rust, C++, Python, Go)",
      plain: "The breakthrough lies in low-level math and the native engine — inventing yet another general programming language from scratch makes zero sense.",
      sectors: "General application development, web, enterprise scripting",
      proof: "Right strategy: sovereign C11 ABI core + optional external wrappers for Rust, C++, Swift, Julia, Go, and Python",
      whyFit: "Languages take a decade to build ecosystems. Shipping ScarCodec math as a zero-dependency drop-in library multiplies adoption without fragmenting effort.",
      mathUsed: "Universal C11 ABI + optional external AOT codegen outside native/, without forcing anyone to switch languages.",
      caveat: "Avoid the classic trap of diluting focus on custom syntax when the real edge is physics and computational geometry."
    },
    rm_neg_symbolic: {
      categoryLabel: "AI, Science & Industry",
      badge: "Limit · Out of Scope",
      title: "Exact Symbolic Algebra & Arbitrary-Precision Math (Millions of Digits)",
      plain: "If your goal is proving exact symbolic theorems or computing Pi to 10 million decimal places without approximation, lattice arithmetic is the wrong tool.",
      sectors: "CAS Systems (Mathematica, SymPy), Number Theory, Arbitrary Precision (GMP)",
      proof: "Use instead: GMP, MPFR, FLINT, SymPy, or Lean 4",
      whyFit: "The native stack is built for real physical signals (measurement noise, extreme dynamic range, strict RAM/power budgets), not infinite symbolic precision.",
      mathUsed: "Finite-precision E8/D4 geometric quantization and 2^E exponent arithmetic.",
      caveat: "Right tool for the job: exact math is used to craft ultra-fast physical approximations, not to replace symbolic provers."
    }
  },

  roadmapPlain: {
    rm_hw_asic: {
      title: "Custom Chip for the Scar Architecture (Ultra-Low Power)",
      proof: "Programmable-chip prototype beating standard GPUs in energy efficiency",
      whyFit: "GPUs burn most of their power moving big numbers from memory. ScarCodec math uses just 1–2 bits per weight, slashing that traffic.",
      caveat: "Limit: fabricating a custom chip costs millions and freezes the design too early. Only makes sense after the AI engine proves large-scale quality on GPUs."
    },
    rm_db_vector: {
      title: "Smart Vector Search & AI Memory Databases (32× Smaller)",
      proof: "Fast search over billions of vectors at 1 bit per dimension, knowing when to say 'unknown' and deleting items without rebuilding the index",
      whyFit: "Today's AI vector databases consume expensive RAM. Geometric compression slashes that footprint and allows per-cartridge removal.",
      caveat: "Limit: pure 1-bit loses fine detail in tight top rankings — the right recipe is ultra-fast 1-bit retrieval followed by top-result refinement."
    },
    rm_db_lakehouse: {
      title: "Integration with Analytical Databases & Scientific Archives",
      proof: "Drop-in connector opening 14 numeric types directly from disk without downloading the whole file",
      whyFit: "Universal ScarCodec already handles 14 numeric types and reads slices with zero extra copy. It only needs 1-line connector packaging.",
      caveat: "Limit: plain-text columns do not benefit from this math; for cold archiving without partial reads, SZ3 and SPERR produce smaller files."
    },
    rm_cloud_5g6g: {
      title: "5G / 6G Networks & High-Capacity Antennas",
      proof: "8×–10× radio signal compression + directional interference cleaning under half a millisecond",
      whyFit: "Modern cell towers move huge volumes of complex radio signals under heavy directional interference — a direct fit for Behrens–Scharf filters.",
      caveat: "Limit: telecom follows strict international standards and needs GPU or custom-chip acceleration to encode under 1 millisecond."
    },
    rm_q_computer_ctrl: {
      title: "Quantum Supercomputer — Classical Control Electronics",
      proof: "Ultra-fast chip prototype cleaning qubit crosstalk under half a microsecond + fault monitoring",
      whyFit: "A real quantum computer relies on ultra-fast classical electronics around it to read tiny signals without neighboring qubits interfering.",
      caveat: "Limit: requires direct custom-chip programming (a normal GPU takes ~12–15 microseconds per call, too slow for quantum error correction) and does not replace standard quantum decoders."
    },
    rm_math_leech: {
      title: "New 24-Dimensional Geometry (Under 1 Bit per Weight)",
      proof: "~25% tighter packing than the current 8-dimensional crystal with less distortion",
      whyFit: "Today numbers pack into the optimal 8D lattice. Stepping up to the mathematically optimal 24D lattice squeezes model size further while preserving fidelity.",
      caveat: "Limit: there is a hard mathematical floor (~0.75 bit per number before metadata) and 24D blocks take more CPU effort to decode than 8D."
    },
    rm_math_lie_groups: {
      title: "Reversible Rotations for Complex Waves & Physics Simulations",
      proof: "Long simulations (100k steps) without gradual loss of stability or energy",
      whyFit: "The same reversible math that avoids storing giant training tapes extends naturally to complex waves, mechanics, and 3D robotics.",
      caveat: "Limit: by mathematical physics, these integrators keep energy oscillating within a tight bound (not exact zero error) and cost more math per step."
    },
    rm_math_grassmann: {
      title: "Anti-Interference Filter That Tracks Moving Sources",
      proof: "Track moving satellites, drones, or cars generating noise without stopping to recalibrate from scratch",
      whyFit: "Combines the signal-preserving oblique filter with continuous geometric rotations to follow shifting interference automatically.",
      caveat: "Limit: if noise shifts faster than the sensor samples or arrives uniformly from every direction, no directional filter can separate it."
    },
    rm_math_tsallis_ot: {
      title: "Adaptive Focus & 3D Generation Without Traditional Noise",
      proof: "Generate 3D shapes, molecules, and robot motions in few steps with fixed memory",
      whyFit: "Direct engine evolution: automatically adjust focus between crisp precision and creativity while generating directly on the geometric sphere.",
      caveat: "Limit: only certain focus levels have instant closed-form formulas; other values require extra iterative steps that slow each turn."
    },
    rm_math_photonics: {
      title: "Bridge to Future Optical Chips (Computing with Light)",
      proof: "Translate the architecture's reversible rotations directly into optical circuits",
      whyFit: "Future photonic chips execute mathematical rotations passively with beams of light — matching the core transport of the native architecture.",
      caveat: "Realistic limit: surrounding electronics on optical chips (lasers and converters) still draw heavy power today, and parts of the stack still need conventional silicon."
    },
    rm_ai_scale_h1: {
      proof: "Speed up real NVIDIA training (validating projected gain over the initial mark) and scale past 500 million parameters"
    },
    rm_neg_pqc: {
      title: "Post-Quantum Cryptography (Do NOT Use This Geometry)",
      whyFit: "Post-quantum cryptography relies on giant lattices impossible to open without a secret key; this geometry was chosen precisely because it opens instantly with no secret.",
      caveat: "Never try to use ScarCodec as a cryptographic cipher — always use audited official security standards."
    },
    rm_neg_lossless: {
      whyFit: "To open any slice instantly without reading neighbors, long-range entropy compression is skipped; 100% lossless mode simply stores data intact with a small header.",
      caveat: "Choose lossless mode only if you need to mix lossless and compressed slices inside the same instant-access file."
    },
    rm_neg_tiny_mcu: {
      whyFit: "Even though far lighter than standard AI stacks, the native library still needs small lookup tables and tens of kilobytes of working RAM — too big for tiny 8-bit chips.",
      caveat: "In standard software, the practical floor is modern 32-bit microcontrollers with at least 64 KB of memory."
    },
    rm_neg_llm_frontier_today: {
      whyFit: "Honest engineering separates a working bench engine from a giant model trained on trillions of words — the scale and training-speed milestone still has to be won."
    }
  }
};
