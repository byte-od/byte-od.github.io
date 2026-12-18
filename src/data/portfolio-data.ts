export interface ProjectData {
  id: string;
  title: string;
  badge: string;
  category: 'foundation_llm' | 'spatial_physical' | 'embodied_origin';
  featured?: boolean;
  summary: string;
  details: string[];
  techStack: string[];
  githubUrl?: string;
  colabUrl?: string;
  paperUrl?: string;
  labAnchor?: string;
  specs?: string;
  metrics?: { label: string; value: string }[];
}

export interface PortfolioInfo {
  name: string;
  title: string;
  subtitle: string;
  email: string;
  location: string;
  github: string;
  mosRepo: string;
  auraRepo: string;
  zenodoDoi: string;
  zenodoUrl: string;
  linkedin: string;
}

export const PORTFOLIO_INFO_EN: PortfolioInfo = {
  name: 'Julio Cesar da Costa Reis Filho',
  title: 'Independent Researcher — Scar-Cache, ScarCodec v7.2.1 & SCache O(1)',
  subtitle:
    'Independent researcher (Byte-OD, ORCID 0009-0002-0030-5296) creating Scar-Cache / ScarCodec v7.2.1 (zero-dependency native C11/SIMD, Apple Metal & CUDA with .fits/.nc/.npy bench-file & pkg-config, Paper 1 Zenodo DOI 10.5281/zenodo.25297999 across 25 public archives, Software Archive v7.2.0 DOI 10.5281/zenodo.25393860), Associative SCache O(1), Mixture of Scars (MoS), PointScarFlow v1.0, and AURA / System One.',
  email: 'reisfilho1116@gmail.com',
  location: 'Global / Remote',
  github: 'https://github.com/byte-od',
  mosRepo: 'https://github.com/byte-od/mixture-of-scars',
  auraRepo: 'https://github.com/byte-od/system_one',
  zenodoDoi: '10.5281/zenodo.25297999',
  zenodoUrl: 'https://doi.org/10.5281/zenodo.25297999',
  linkedin: 'https://linkedin.com/in/juliocrfilho',
};

export const PORTFOLIO_INFO_PT: PortfolioInfo = {
  name: 'Julio Cesar da Costa Reis Filho',
  title: 'Pesquisador Independente — Scar-Cache, ScarCodec v7.2.1 & SCache O(1)',
  subtitle:
    'Pesquisador independente (Byte-OD, ORCID 0009-0002-0030-5296) criando o Scar-Cache / ScarCodec v7.2.1 (biblioteca nativa C11/SIMD, Apple Metal e CUDA sem dependências externas com bench-file .fits/.nc/.npy e pkg-config, Paper 1 Zenodo DOI 10.5281/zenodo.25297999 em 25 arquivos públicos, Arquivo de Software v7.2.0 DOI 10.5281/zenodo.25393860), SCache Associativo O(1), Mixture of Scars (MoS), PointScarFlow v1.0 e AURA / System One.',
  email: 'reisfilho1116@gmail.com',
  location: 'Global / Remoto',
  github: 'https://github.com/byte-od',
  mosRepo: 'https://github.com/byte-od/mixture-of-scars',
  auraRepo: 'https://github.com/byte-od/system_one',
  zenodoDoi: '10.5281/zenodo.25297999',
  zenodoUrl: 'https://doi.org/10.5281/zenodo.25297999',
  linkedin: 'https://linkedin.com/in/juliocrfilho',
};

export const PROJECTS_EN: ProjectData[] = [
  {
    id: 'scarfield-v7',
    title: 'ScarField v7.0 — Post-Transformer Zero-Legacy Geodesic Engine (E8 1.000 bpw)',
    badge: '🪐 Frontier R&D · Zero ReLU/Softmax/RoPE',
    category: 'foundation_llm',
    featured: true,
    specs: '1.87 MiB E8 (9.22x↓) · Chunkwise WY 306.9x · Cayley O(1) 11.65x↓ · 100% Unseen PIN',
    summary:
      'Pure Post-Transformer foundation architecture pretrained Tabula Rasa on NVIDIA A100-SXM4-40GB with zero legacy Transformer components (0 nn.Linear, 0 ReLU/SwiGLU, 0 Softmax/exp, 0 RMSNorm, 0 integer RoPE, 0 static BPE, 0 AdamW), accelerated 58.76x on CPU via decoupled ScarCodec C99/SIMD.',
    details: [
      'Gosset E8 1.000 bpw Lattice + Ternary {-1,0,+1} Atomic Scars: Packs 240 minimal E8 roots + 0x00 vacuum + 15 Hadamard shells into 4 KB L1 SRAM (1.87 MiB total vs 17.26 MiB Dense FP16 = 9.22x smaller, 1.2e-7 PTQ shock).',
      'Reversible Symplectic Cayley-Woodbury ODE + Chunkwise WY Scan: Achieves 306.87x parallel scan speedup (25.09 ms vs 7,698.57 ms) and 11.65x CUDA activation VRAM savings on A100, plus 32.98% adaptive S1/S2 compute savings.',
      '1-Hop Causal Kalman-Scar Bus (129.0 KB, Δ = +0 B): Recalls unseen 3-digit PINs at 100.0% (T=96, 160) and 75.0% out-of-distribution (T=512 = 32x ring_len=16), where matched DenseByteTransformer FP16 scores 0.0%.',
      'Tsallis-1.5 Zero-Softmax Simplex & 0x00 Vacuum Abstention: Produces 98.25% exact 0.0 sparsity, 16/16 (100%) out-of-cone 0x00 abstention (0/16 Dense), > 0.986 PT/ES/FR <-> EN S_world alignment (0 Procrustes), and 86/96 Zero-SGD .uscar routing.',
      'Decoupled ScarCodec C99/SIMD Synergy: Zero-pickle .sfield.scar mmap container (1.88 MiB vs 18.36 MiB .pt, 12.1 ms cold-start) cuts E8 live RAM 31.68x and accelerates interactive CPU S1 reflex 58.76x (cos = 1.0).',
    ],
    techStack: ['ScarField v7.0', 'Gosset E8 1bpw', 'Reversible Cayley', '1-Hop Kalman-Scar', 'Tsallis-1.5', 'RiemannianMuon'],
    githubUrl: 'https://github.com/byte-od/mixture-of-scars/tree/main/native',
    metrics: [
      { label: 'Unseen PIN @ T=160 / 512', value: '100% / 75% (vs 0% Dense)' },
      { label: 'A100 WY / CPU C-SIMD', value: '306.9x / 58.8x Faster' },
    ],
  },
  {
    id: 'scarnative-v6',
    title: 'ScarNativeLM v6.0 — Shared-Stage MoS & Dual-Tier O(1) Foundation Engine',
    badge: '🌱 Tabula Rasa A100 · v6.0',
    category: 'foundation_llm',
    featured: true,
    specs: 'Zero nn.Linear · Shared-Stage VQ4 + MoS · Chunkwise WY 12.63x · 26 WGSL Shaders',
    summary:
      'Complete Scar-Native foundation architecture pretrained 100% from scratch (t = 0, zero pretrained weights, zero nn.Linear) on NVIDIA A100 with Shared-Stage VQ4 substrates, Directional ReLU INT4 MoS Scar Experts, Dual-Tier O(1) SCache, mos-digest 4 KB cartridges, and native <abstain> epistemic gating.',
    details: [
      'Shared-Stage Universal VQ4 Substrates + Sequential Stage-Streaming: Anchors groups of layers to shared D4-LUT256 VQ4-STE bases differentiated by per-layer INT4-STE identity scars and Top-k Directional ReLU MoS Scar Experts (Shaders #23–#24, 0.000000 KL PTQ shock, Held-out PPL 1.395 vs 1.583 Dense FP16).',
      'Parallel Chunkwise WY Widrow-Hoff Scan + Dual-Tier O(1) SCache: Trains 12.63x faster on A100 Tensor Cores while combining RoPE Sinks + Sliding Ring + Surprise-Routed Micro-Pages + Widrow-Hoff W_scar in strict O(1) VRAM (Shaders #25–#26, 100.0% passkey recall up to T = 567, Δ = +0 B).',
      'mos-digest Compiler + Orthogonal Procrustes R_lang ∈ SO(D): Batch-compiles raw English Markdown documents into 4 KB-aligned HTTP 206 .scarstore cartridges (0 trunk SGD) firing across PT, EN, ES, and FR.',
      'Document-Level 0x00 GDPR Wipe & Native <abstain>: Physically zeroes an entire document’s cartridges in < 0.2 ms with exact 0.00000000 Δlogits on unrelated tasks and native <abstain> (id=14) abstention on ungrounded queries.',
      'Scales to v6-Frontier (96L, d=8192) in 4.36 GiB MoS-LRU VRAM (0.91 GiB Stage-Streaming) vs ~205 GiB Dense+128K KV, with cos > 0.99999 parity across 26 WebGPU WGSL 1.0 shaders.',
    ],
    techStack: ['ScarNativeLM v6.0', 'Shared-Stage MoS', 'Dual-Tier SCache O(1)', 'Chunkwise WY', '26 WGSL Shaders', 'mos-digest R_lang'],
    githubUrl: 'https://github.com/byte-od/mixture-of-scars',
    paperUrl: 'https://doi.org/10.5281/zenodo.24172784',
    metrics: [
      { label: 'PTQ Packing Shock', value: '0.000000 KL' },
      { label: 'v6-Frontier 96L Peak', value: '0.91 GiB Stream (O(1))' },
    ],
  },
  {
    id: 'mos-scache-72b',
    title: 'Mixture of Scars (MoS) & Associative SCache O(1)',
    badge: '⚡ 72.7B in 2.40 GB VRAM · O(1) SCache',
    category: 'foundation_llm',
    featured: true,
    specs: '80 Layers in 2.40 GB · 34.8 KB L1 SCache · HTTP 206 ScarStore · Kaggle 0.625',
    summary:
      'Decouples frontier Transformer scale and sequence length from GPU VRAM via sequential VQ4/INT4 + ASVD scar streaming and O(1) Widrow-Hoff associative memory, validated on 72.7B single-GPU streaming and client-side WebGPU Qwen2.5-3B engines.',
    details: [
      'Executes all 80 layers of Qwen2.5-72B on a single 16 GB GPU with peak VRAM strictly <= 2.40 GB by streaming quantized base blocks + low-rank residual scars and freeing each group immediately.',
      'Replaces 32.77 GB linear O(T) KV Cache at 100,000 tokens with constant O(1) SCache (Attention Sinks + Widrow-Hoff delta-rule associative matrix + circular window, Δ = +0 B).',
      'Validated on a client-side WebGPU Qwen2.5-3B prototype (1,601.55 MiB Track 2.5 ProtectedInt4Scar, 36 layers, zero Python/ONNX) with 41 HTTP/1.1 206 Partial Content cartridges routed at Layer 23 (P_⊥lang) across PT, EN, ES, and FR.',
      'Includes an out-of-cone epistemic causal split guard when 0 ScarStore cartridges fire and deterministic CJK script-subspace masking.',
      'Validated externally on the Kaggle Name That LLM benchmark (0.625 public score under strict <= 2.2 GB VRAM via Golden-Slice MoS + Tri-Compass).',
    ],
    techStack: ['MoS Streaming', 'SCache O(1)', 'ProtectedInt4Scar', 'HTTP 206 ScarStore', 'WebGPU WGSL', 'Tri-Compass'],
    githubUrl: 'https://github.com/byte-od/mixture-of-scars',
    colabUrl: 'https://colab.research.google.com/github/byte-od/mixture-of-scars/blob/main/native/colab/Scar_Lean_Train_Colab_80GB.ipynb',
    paperUrl: 'https://doi.org/10.5281/zenodo.24172784',
    metrics: [
      { label: '72.7B Peak VRAM', value: '2.40 GB (80L)' },
      { label: '100k Context Cache', value: '34.8 KB vs 32.8 GB' },
    ],
  },
  {
    id: 'pointscarflow-v1',
    title: 'PointScarFlow v1.0 — Continuous 3D Scar-Native Rectified Flow',
    badge: '✦ 3D OT Flow · 12 WGSL Shaders',
    category: 'spatial_physical',
    featured: true,
    specs: '11.85M ScarNative Params · 3.87 MiB Shard · 1,024 Pts in 86.45 ms WebGPU',
    summary:
      'Continuous 3D point-cloud Optimal-Transport Rectified Flow generator built 100% with ScarNativeLinear (D4-LUT256 VQ4-STE, zero nn.Linear, zero preset catalog), conditioned directly on language-invariant Layer 23 P_⊥lang latents.',
    details: [
      'Integrates an optimal-transport velocity field dx/dt = v_θ(x_t, t, z_⊥lang) from a continuous Fibonacci sphere (t = 0) into arbitrary 3D point manifolds (t = 1) in 4 guided Euler steps on WebGPU.',
      '11.85M parameters packed into a 3.87 MiB binary shard (4,057,768 B) via D4-LUT256 VQ4-STE + INT4-STE with O(N·M) Dual Cross-Attention (N = 1,024 points <-> M = 32 induced geometric parts).',
      'Executed 100% client-side by 12 custom WGSL 1.0 compute shaders with 86.45 ms median 4-step latency on Apple M2 WebGPU and cos > 0.99999 PyTorch-vs-WGSL parity.',
      'Trained and self-distilled on NVIDIA A100 over 3,960 unique 3D OT manifolds and 10,112 multilingual prompts, achieving 7.51x held-out Chamfer-L2 reduction vs sphere baseline (0.0621 vs 0.4663).',
      'Inherits language-invariant 3D synthesis automatically from P_⊥lang: PT<->EN = 0.9978, ES<->EN = 0.9977, FR<->EN = 0.9974 shape cosine.',
    ],
    techStack: ['PointScarFlow', 'OT Rectified Flow', '12 WGSL Shaders', 'VQ4-STE 3.87 MiB', 'Dual Cross-Attn O(NM)', 'P_⊥lang 3D'],
    githubUrl: 'https://github.com/byte-od/mixture-of-scars',
    metrics: [
      { label: '4-Step WebGPU Latency', value: '86.45 ms (1,024 pts)' },
      { label: 'Cross-Lingual 3D Cos', value: '0.9978 (PT/EN/ES/FR)' },
    ],
  },
  {
    id: 'scarcodec-v6',
    title: 'ScarCodec v7.2.1 & Paper 1 — Native C11/Metal/CUDA Scientific Compression (25 Archives)',
    badge: '📡 Release v7.2.1 · Paper 1 Zenodo v4.0.0 · 0.334 µs O(1)',
    category: 'spatial_physical',
    featured: true,
    specs: '25 SHA-256 Archives (82.85 MB) · 141.9 GB/s H100 · 0.000 °C Bleed · 47,393 Assertions',
    summary:
      'Self-contained, zero-third-party-dependency native C11/SIMD, Apple Metal Zero-Copy, and NVIDIA CUDA library (Release v7.2.1: .npy v1/v2/v3 loader, scar-cli bench-file, CMake install/pkg-config & 60s Quickstart) published in Paper 1 (Zenodo DOI 10.5281/zenodo.25297999, commit eb455b7) across 25 SHA-256 public physical archives (1992–2026: JWST MIRI 2D/3D, SRG/eROSITA DR1, NOAA OISST v2.1, LIGO O4a, Noto 2024).',
    details: [
      '25 Public Physical Archives (16 Classic v2 + 9 Modern v3, 82.85 MB): ScarCodec VQ4 achieves lower RMSE than ZFP 1.0.1 fixed-rate on 7/8 Classic v2 (1.10x–2.76x) and 8/8 Modern v3 datasets (1.40x–4.33x), reaching 4.67x lower RMSE and 157.2x lower X-ray peak error on eROSITA DR1 E8, 6.23x lower float64 LIGO O4a error, and 0.000000 °C land bleed (vs. 40.0 °C on NOAA v2.1 and 25.0–41.0 °C on NOAA v2).',
      'Built-In NaN Bitmask & 0.334 µs O(1) mmap Seek: Preserves 100% of raw 2D FITS NaNs in a single O(1)-seekable ScarBlockViewV6 container on 4/4 raw 2D archives where SPERR 0.8.5 aborts with SIGABRT on 5/5 raw-NaN files.',
      'GPU & Zarr v3 Throughput: 141.9 GB/s device-resident kernel-only 2D decode on H100 (L2-hot, excluding PCIe), 44.3 GB/s 3D spectral SVD projection on L4, SC2DSCAR v2/v3, SCARNDv1, and SZR6 v2 (14-dtype Zarr v3).',
      'Seismology & Scope Transparency: Highest STA/LTA profile cosine (0.99809, offset -19 samples vs. +5 SPERR) on 40 Hz Noto 2024 BHZ at ~8.55x, with a full Scope & Limitations section detailing where SZ3, SPERR, ZFP variable-rate, and C-Blosc2 remain superior.',
    ],
    techStack: ['C11/SIMD', 'Apple Metal', 'NVIDIA CUDA', 'SC2DSCAR v2/v3', 'SZR6 Zarr v3', 'SCache O(1)'],
    githubUrl: 'https://github.com/byte-od/mixture-of-scars/tree/eb455b7/paper_latex/paper1_scientific_scarcodec/reproducibility',
    paperUrl: 'https://doi.org/10.5281/zenodo.25297999',
    labAnchor: '#painel',
    metrics: [
      { label: 'O(1) Seek / H100 2D Decode', value: '0.334 µs · 141.9 GB/s' },
      { label: 'eROSITA Peak / NOAA Bleed', value: '157.2x < ZFP-FR · 0.000 °C' },
    ],
  },
  {
    id: 'aura-system-one',
    title: 'AURA / System One — Origin of GradientScarMemory (34.8 KB)',
    badge: '🧬 Origin of SCache · Embodied Deep RL',
    category: 'embodied_origin',
    specs: '34.8 KB GradientScarMemory · Frontier Ghost-Jump Scouts · 0.23 ms CPU S1',
    summary:
      'The embodied Deep Reinforcement Learning engine where the constant 34.8 KB O(1) GradientScarMemory (SCache), surprise-gated exponential retention (Surprise = R_0 - V(s_0)), Frontier Ghost-Jump Scouts, and Tri-Compass invariant representation were born.',
    details: [
      'Birthplace of SCache O(1): GradientScarMemory replaces unbounded episodic history with a fixed 34.8 KB surprise-weighted associative scar buffer modulated by temporal prediction shock (R_0 - V(s_0)).',
      'Frontier Ghost-Jump Scouts probe high-entropy state bifurcations ahead in time (> 2,000 FPS batched lookahead with strict curriculum isolation) and write shock scars directly into SCache.',
      'UniversalS1Agent executes deterministic bare-CPU reflexive inference in 0.23 ms P50 latency (~1.6M parameters) with full epistemic telemetry (confidence, normalized entropy, margin p_1 - p_2).',
      'Trained across 450M+ steps in 128 parallel C++/Rust environments, establishing the surprise-gated memory and orthogonal subspace principles that evolved into MoS, SCache O(1), ScarCodec, and ScarNativeLM.',
    ],
    techStack: ['GradientScarMemory 34.8 KB', 'Frontier Scouts', 'Tri-Compass', 'UniversalS1Agent', 'Rust / PyTorch'],
    githubUrl: 'https://github.com/byte-od/system_one',
    labAnchor: '#aura-origin',
    metrics: [
      { label: 'GradientScarMemory', value: '34.8 KB Constant O(1)' },
      { label: 'S1 Reflex Latency', value: '0.23 ms CPU P50' },
    ],
  },
];

export const PROJECTS_PT: ProjectData[] = [
  {
    id: 'scarfield-v7',
    title: 'ScarField v7.0 — Motor Geodésico Pós-Transformer Zero-Legado (E8 1,000 bpw)',
    badge: '🪐 P&D de Fronteira · Zero ReLU/Softmax/RoPE',
    category: 'foundation_llm',
    featured: true,
    specs: '1,87 MiB E8 (9,22x↓) · Chunkwise WY 306,9x · Cayley O(1) 11,65x↓ · 100% PIN Inédito',
    summary:
      'Arquitetura fundacional Pós-Transformer pura pré-treinada Tabula Rasa em NVIDIA A100-SXM4-40GB sem nenhum componente legado de Transformers (0 nn.Linear, 0 ReLU/SwiGLU, 0 Softmax/exp, 0 RMSNorm, 0 RoPE inteiro, 0 BPE fixo, 0 AdamW), acelerada 58,76x em CPU via ScarCodec C99/SIMD desacoplado.',
    details: [
      'Reticulado Gosset E8 de 1,000 bpw + Cicatrizes Atômicas Ternárias {-1,0,+1}: Empacota 240 raízes mínimas de E8 + vácuo 0x00 + 15 âncoras Hadamard em 4 KB L1 (1,87 MiB vs 17,26 MiB FP16 Denso = 9,22x menor, choque PTQ 1,2e-7).',
      'EDO Simplética Reversível de Cayley-Woodbury + Scan Chunkwise WY: Atinge 306,87x de speedup no scan paralelo (25,09 ms vs 7.698,57 ms) e 11,65x menos VRAM de ativação na A100, além de 32,98% de economia adaptativa S1/S2.',
      'Barramento Central Kalman-Scar Causal de 1 Salto (129,0 KB, Δ = +0 B): Copia PINs inéditos de 3 dígitos com 100,0% (T=96, 160) e 75,0% fora da distribuição (T=512 = 32x o anel local R=16), onde o DenseByteTransformer FP16 marca 0,0%.',
      'Simplex Tsallis-1.5 Sem Softmax & Abstenção 0x00: Gera 98,25% de zeros exatos, 16/16 (100%) de abstenção por vácuo 0x00 fora do cone (0/16 Denso), alinhamento S_world PT/ES/FR <-> EN > 0,986 (0 Procrustes) e 86/96 em cartuchos .uscar Zero-SGD.',
      'Sinergia ScarCodec C99/SIMD Desacoplado: Container zero-pickle .sfield.scar mmap (1,88 MiB vs 18,36 MiB .pt, cold-start de 12,1 ms) reduz a RAM viva dos operadores E8 em 31,68x e acelera o reflexo interativo S1 em CPU em 58,76x (cos = 1,0).',
    ],
    techStack: ['ScarField v7.0', 'Gosset E8 1bpw', 'Cayley Reversível', '1-Hop Kalman-Scar', 'Tsallis-1.5', 'RiemannianMuon'],
    githubUrl: 'https://github.com/byte-od/mixture-of-scars/tree/main/native',
    metrics: [
      { label: 'PIN Inédito @ T=160 / 512', value: '100% / 75% (vs. 0% Denso)' },
      { label: 'WY A100 / C-SIMD CPU', value: '306,9x / 58,8x Mais Rápido' },
    ],
  },
  {
    id: 'scarnative-v6',
    title: 'ScarNativeLM v6.0 — Motor Fundacional Shared-Stage MoS & Dual-Tier O(1)',
    badge: '🌱 Tabula Rasa A100 · v6.0',
    category: 'foundation_llm',
    featured: true,
    specs: 'Zero nn.Linear · Shared-Stage VQ4 + MoS · Chunkwise WY 12,63x · 26 Shaders WGSL',
    summary:
      'Arquitetura fundacional Scar-Native completa pré-treinada 100% do zero (t = 0, zero pesos pré-treinados, zero nn.Linear) em NVIDIA A100 com substratos VQ4 compartilhados por estágio, Especialistas MoS Direcionais ReLU INT4, SCache Dual-Tier O(1), cartuchos mos-digest de 4 KB e token epistêmico nativo <abstain>.',
    details: [
      'Substratos Universais VQ4 Compartilhados por Estágio + Stage-Streaming Sequencial: Ancora grupos de camadas a bases D4-LUT256 VQ4-STE compartilhadas diferenciadas por cicatrizes de identidade INT4-STE e Especialistas MoS Direcionais ReLU Top-k (Shaders #23–#24, 0,000000 KL PTQ, PPL held-out 1,395 vs 1,583 Denso FP16).',
      'Scan Paralelo Chunkwise WY Widrow-Hoff + SCache Dual-Tier O(1): Treina 12,63x mais rápido em Tensor Cores A100 combinando RoPE Sinks + Anel Deslizante + Micropáginas por Surpresa + Widrow-Hoff W_scar em VRAM estritamente O(1) (Shaders #25–#26, 100,0% passkey até T = 567, Δ = +0 B).',
      'Compilador mos-digest + Procrustes Ortogonal R_lang ∈ SO(D): Compila documentos Markdown em inglês para cartuchos .scarstore HTTP 206 alinhados a páginas de 4 KB (0 SGD no tronco) disparando em PT, EN, ES e FR.',
      'Limpeza LGPD 0x00 por Documento & <abstain> Nativo: Zera fisicamente todos os cartuchos de um documento em < 0,2 ms com Δlogits = 0,00000000 em tarefas não-relacionadas e emissão nativa de <abstain> (id=14) fora do cone.',
      'Escala para v6-Frontier (96L, d=8192) em 4,36 GiB MoS-LRU (0,91 GiB em streaming por estágio) contra ~205 GiB Denso+128K KV, com paridade cos > 0,99999 nos 26 compute shaders WebGPU WGSL 1.0.',
    ],
    techStack: ['ScarNativeLM v6.0', 'Shared-Stage MoS', 'Dual-Tier SCache O(1)', 'Chunkwise WY', '26 Shaders WGSL', 'mos-digest R_lang'],
    githubUrl: 'https://github.com/byte-od/mixture-of-scars',
    paperUrl: 'https://doi.org/10.5281/zenodo.24172784',
    metrics: [
      { label: 'Choque PTQ no Empacotamento', value: '0,000000 KL' },
      { label: 'Pico v6-Frontier 96L', value: '0,91 GiB Streaming (O(1))' },
    ],
  },
  {
    id: 'mos-scache-72b',
    title: 'Mixture of Scars (MoS) & SCache Associativo O(1)',
    badge: '⚡ 72,7B em 2,40 GB VRAM · SCache O(1)',
    category: 'foundation_llm',
    featured: true,
    specs: '80 Camadas em 2,40 GB · SCache L1 34,8 KB · ScarStore HTTP 206 · Kaggle 0,625',
    summary:
      'Desacopla a escala de modelos de fronteira e o horizonte de contexto da VRAM via streaming sequencial de fatias VQ4/INT4 + ASVD e memória associativa Widrow-Hoff O(1), validado em execução de 72,7B em GPU única e em protótipo WebGPU Qwen2.5-3B.',
    details: [
      'Executa todas as 80 camadas do Qwen2.5-72B em uma única GPU de 16 GB com pico estrito <= 2,40 GB de VRAM via streaming de blocos base quantizados + cicatrizes residuais de posto baixo e desalocação imediata.',
      'Substitui 32,77 GB de KV Cache linear O(T) em 100.000 tokens por SCache O(1) constante (Attention Sinks + matriz associativa Widrow-Hoff + janela circular, Δ = +0 B).',
      'Validado em protótipo WebGPU Qwen2.5-3B no navegador (1.601,55 MiB Track 2.5 ProtectedInt4Scar, 36 camadas, zero Python/ONNX) com 41 cartuchos HTTP/1.1 206 Partial Content roteados na Camada 23 (P_⊥lang) em PT, EN, ES e FR.',
      'Inclui guarda epistêmica por split causal fora do cone quando 0 cartuchos ScarStore disparam e máscara determinística de subespaço CJK.',
      'Validado externamente na competição Kaggle Name That LLM (score público 0,625 em <= 2,2 GB VRAM via Golden-Slice MoS + Tri-Compass).',
    ],
    techStack: ['MoS Streaming', 'SCache O(1)', 'ProtectedInt4Scar', 'HTTP 206 ScarStore', 'WebGPU WGSL', 'Tri-Compass'],
    githubUrl: 'https://github.com/byte-od/mixture-of-scars',
    colabUrl: 'https://colab.research.google.com/github/byte-od/mixture-of-scars/blob/main/native/colab/Scar_Lean_Train_Colab_80GB.ipynb',
    paperUrl: 'https://doi.org/10.5281/zenodo.24172784',
    metrics: [
      { label: 'Pico VRAM em 72,7B', value: '2,40 GB (80L)' },
      { label: 'Cache em 100k Tokens', value: '34,8 KB vs 32,8 GB' },
    ],
  },
  {
    id: 'pointscarflow-v1',
    title: 'PointScarFlow v1.0 — Fluxo Retificado 3D Contínuo Scar-Native',
    badge: '✦ Fluxo OT 3D · 12 Shaders WGSL',
    category: 'spatial_physical',
    featured: true,
    specs: '11,85M Parâm. ScarNative · Shard 3,87 MiB · 1.024 Pts em 86,45 ms WebGPU',
    summary:
      'Gerador contínuo de nuvens de pontos 3D via Optimal-Transport Rectified Flow construído 100% com ScarNativeLinear (D4-LUT256 VQ4-STE, zero nn.Linear, zero catálogo pré-definido), condicionado diretamente em latentes invariantes a idioma P_⊥lang da Camada 23.',
    details: [
      'Integra um campo de velocidade de transporte ótimo dx/dt = v_θ(x_t, t, z_⊥lang) a partir de uma esfera contínua de Fibonacci (t = 0) até variedades geométricas 3D arbitrárias (t = 1) em 4 passos de Euler na WebGPU.',
      '11,85M parâmetros empacotados em um shard binário de 3,87 MiB (4.057.768 B) via D4-LUT256 VQ4-STE + INT4-STE com Atenção Cruzada Dupla O(N·M) (N = 1.024 pontos <-> M = 32 partes geométricas induzidas).',
      'Executado 100% no cliente por 12 compute shaders WGSL 1.0 customizados com latência mediana de 86,45 ms (4 passos) em Apple M2 WebGPU e paridade PyTorch-vs-WGSL cos > 0,99999.',
      'Treinado e autodestilado em NVIDIA A100 sobre 3.960 variedades 3D OT e 10.112 prompts multilíngues, atingindo redução de 7,51x em Chamfer-L2 held-out contra a esfera base (0,0621 vs 0,4663).',
      'Herda síntese 3D invariante a idioma automaticamente de P_⊥lang: cosseno geométrico 3D PT<->EN = 0,9978, ES<->EN = 0,9977, FR<->EN = 0,9974.',
    ],
    techStack: ['PointScarFlow', 'OT Rectified Flow', '12 Shaders WGSL', 'VQ4-STE 3,87 MiB', 'Dual Cross-Attn O(NM)', 'P_⊥lang 3D'],
    githubUrl: 'https://github.com/byte-od/mixture-of-scars',
    metrics: [
      { label: 'Latência 4 Passos WebGPU', value: '86,45 ms (1.024 pts)' },
      { label: 'Cosseno 3D Multilíngue', value: '0,9978 (PT/EN/ES/FR)' },
    ],
  },
  {
    id: 'scarcodec-v6',
    title: 'ScarCodec v7.2.1 & Paper 1 — Compressão Científica Nativa C11/Metal/CUDA (25 Arquivos)',
    badge: '📡 Release v7.2.1 · Paper 1 Zenodo v4.0.0 · 0,334 µs O(1)',
    category: 'spatial_physical',
    featured: true,
    specs: '25 Arquivos SHA-256 (82,85 MB) · 141,9 GB/s H100 · 0,000 °C Sangramento · 47.393 Asserções',
    summary:
      'Biblioteca nativa C11/SIMD, Apple Metal Zero-Copy e NVIDIA CUDA sem dependências externas (Release v7.2.1: carregador .npy v1/v2/v3, scar-cli bench-file, CMake install/pkg-config e Guia Rápido de 60s) publicada no Paper 1 (Zenodo DOI 10.5281/zenodo.25297999, commit eb455b7) sobre 25 arquivos públicos de física SHA-256 (1992–2026: JWST MIRI 2D/3D, SRG/eROSITA DR1, NOAA OISST v2.1, LIGO O4a e Noto 2024).',
    details: [
      '25 Arquivos Públicos de Física (16 Clássicos v2 + 9 Modernos v3, 82,85 MB): ScarCodec VQ4 supera o ZFP 1.0.1 (taxa fixa) em RMSE em 7/8 Clássicos v2 (1,10x–2,76x) e 8/8 Modernos v3 (1,40x–4,33x), atingindo 4,67x menor RMSE e 157,2x menor erro de pico em raios-X no eROSITA DR1 E8, 6,23x menor erro float64 no LIGO O4a e 0,000000 °C de sangramento continental (vs. 40,0 °C no NOAA v2.1 e 25,0–41,0 °C no NOAA v2).',
      'Máscara NaN Nativa & Busca O(1) mmap em 0,334 µs: Preserva 100% dos NaNs em 4/4 arquivos FITS 2D brutos em um único container ScarBlockViewV6 onde o SPERR 0.8.5 aborta com SIGABRT em 5/5 arquivos com NaN bruto.',
      'Vazão em GPU & Zarr v3: 141,9 GB/s na decodificação 2D residente em H100 (kernel L2-hot, sem PCIe), 44,3 GB/s em projeção espectral 3D na L4, SC2DSCAR v2/v3, SCARNDv1 e SZR6 v2 (14 dtypes Zarr v3).',
      'Sismologia & Transparência de Escopo: Maior cosseno STA/LTA (0,99809, deslocamento -19 amostras vs. +5 SPERR) no Noto 2024 BHZ 40 Hz a ~8,55x, acompanhado de seção completa de Escopo e Limitações indicando onde SZ3, SPERR, ZFP (taxa variável) e C-Blosc2 seguem superiores.',
    ],
    techStack: ['C11/SIMD', 'Apple Metal', 'NVIDIA CUDA', 'SC2DSCAR v2/v3', 'SZR6 Zarr v3', 'SCache O(1)'],
    githubUrl: 'https://github.com/byte-od/mixture-of-scars/tree/eb455b7/paper_latex/paper1_scientific_scarcodec/reproducibility',
    paperUrl: 'https://doi.org/10.5281/zenodo.25297999',
    labAnchor: '#painel',
    metrics: [
      { label: 'Busca O(1) / H100 Dec. 2D', value: '0,334 µs · 141,9 GB/s' },
      { label: 'eROSITA Pico / NOAA', value: '157,2x < ZFP-FR · 0,000 °C' },
    ],
  },
  {
    id: 'aura-system-one',
    title: 'AURA / System One — Origem do GradientScarMemory (34,8 KB)',
    badge: '🧬 Origem do SCache · Deep RL Incorporado',
    category: 'embodied_origin',
    specs: 'GradientScarMemory 34,8 KB · Batedores Ghost-Jump · 0,23 ms CPU S1',
    summary:
      'O motor de Deep Reinforcement Learning incorporado onde nasceram a memória constante O(1) de 34,8 KB (GradientScarMemory / SCache), a retenção exponencial ponderada por surpresa (Surpresa = R_0 - V(s_0)), os Batedores de Fronteira e a representação invariante Tri-Compass.',
    details: [
      'Origem do SCache O(1): GradientScarMemory substitui históricos episódicos lineares por uma matriz compacta constante de 34,8 KB modulada por choque de surpresa temporal (R_0 - V(s_0)).',
      'Batedores de Fronteira (Frontier Ghost-Jump Scouts) sondam bifurcações de alta entropia à frente no tempo (> 2.000 FPS em lote com isolamento curricular estrito) e gravam cicatrizes de choque diretamente no SCache.',
      'UniversalS1Agent executa inferência reflexiva determinística pura em CPU em 0,23 ms P50 (~1,6M parâmetros) com contrato completo de incerteza epistêmica (confiança, entropia normalizada, margem p_1 - p_2).',
      'Treinado por mais de 450M+ passos em 128 ambientes paralelos C++/Rust, estabelecendo os princípios de memória modulada por surpresa e subespaços ortogonais que evoluíram para MoS, SCache O(1), ScarCodec e ScarNativeLM.',
    ],
    techStack: ['GradientScarMemory 34,8 KB', 'Frontier Scouts', 'Tri-Compass', 'UniversalS1Agent', 'Rust / PyTorch'],
    githubUrl: 'https://github.com/byte-od/system_one',
    labAnchor: '#aura-origin',
    metrics: [
      { label: 'GradientScarMemory', value: '34,8 KB Constante O(1)' },
      { label: 'Latência Reflexiva S1', value: '0,23 ms CPU P50' },
    ],
  },
];

export function getPortfolioInfo(lang: 'en' | 'pt' = 'en'): PortfolioInfo {
  return lang === 'pt' ? PORTFOLIO_INFO_PT : PORTFOLIO_INFO_EN;
}

export function getProjects(lang: 'en' | 'pt' = 'en'): ProjectData[] {
  return lang === 'pt' ? PROJECTS_PT : PROJECTS_EN;
}
