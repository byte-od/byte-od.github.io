import React, { useState, useRef, useEffect, useMemo } from 'react';
import { getPortfolioInfo, getProjects } from '../data/portfolio-data';
import { visitorTelemetry } from '../lib/visitorTelemetry';
import { Send, X, Copy, Check } from 'lucide-react';

interface TerminalModalProps {
  isOpen: boolean;
  onClose: () => void;
  lang?: 'en' | 'pt';
}

interface CommandLog {
  type: 'input' | 'output' | 'system' | 'error';
  text: string;
}

export const TerminalModal: React.FC<TerminalModalProps> = ({ isOpen, onClose, lang = 'en' }) => {
  const [inputVal, setInputVal] = useState('');
  const [copied, setCopied] = useState(false);

  const portfolioInfo = getPortfolioInfo(lang);
  const projects = getProjects(lang);
  const locale = lang === 'pt' ? 'pt-BR' : 'en-US';

  const initialLogs: CommandLog[] = useMemo(
    () => [
      {
        type: 'system',
        text:
          lang === 'pt'
            ? 'Scar-Cache & ScarCodec v7.2.1 — Terminal Interativo (C11 / Metal / CUDA) inicializado.'
            : 'Scar-Cache & ScarCodec v7.2.1 — Interactive Kernel CLI (C11 / Metal / CUDA) initialized.',
      },
      {
        type: 'system',
        text:
          lang === 'pt'
            ? "Digite 'help' para inspecionar os módulos (scarcodec, scache, mos, scarnative, pointscar, aura, zenodo, projects, contact)."
            : "Type 'help' to inspect modules (scarcodec, scache, mos, scarnative, pointscar, aura, zenodo, projects, contact).",
      },
    ],
    [lang]
  );

  const [logs, setLogs] = useState<CommandLog[]>(initialLogs);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setLogs(initialLogs);
  }, [initialLogs]);

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    const focusTimer = setTimeout(() => inputRef.current?.focus(), 100);
    return () => {
      clearTimeout(focusTimer);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen, onClose]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [logs]);

  if (!isOpen) return null;

  const handleCommand = (e: React.FormEvent) => {
    e.preventDefault();
    const cmd = inputVal.trim();
    if (!cmd) return;

    const newLogs: CommandLog[] = [...logs, { type: 'input', text: `$ ${cmd}` }];
    const lower = cmd.toLowerCase();
    const isPt = lang === 'pt';

    if (lower === 'help' || lower === 'ajuda') {
      newLogs.push({
        type: 'output',
        text: isPt
          ? `Comandos do Scar-Cache CLI v7.2.1:
  scarcodec          - ScarCodec v7.2.1 & Paper 1 (C11/Metal/CUDA, bench-file .fits/.nc/.npy, 25 arquivos, 141,9 GB/s H100)
  scache             - SCache Associativo O(1) (Δbytes = 0, .uscar v2 mmap & limpeza 0x00 em 49,0 µs)
  mos                - Mixture of Scars (streaming de 72,7B em <= 2,40 GB VRAM & cartuchos P_⊥lang)
  scarnative         - ScarNativeLM v6.0 (Tabula Rasa D4-LUT256 VQ4-STE, 26 Shaders WGSL & Dual-Tier O(1))
  pointscar          - PointScarFlow v1.0 (Fluxo 3D OT Contínuo em 12 Shaders WGSL, 86,45 ms)
  aura / s1          - AURA / System One (Origem do GradientScarMemory 34,8 KB & Batedores)
  zenodo / papers    - Paper 1 DOI (10.5281/zenodo.25297999) + Série de 10 Papers & 4 Fronteiras (A–D) + Preprints
  projects           - Listar os ${projects.length} pilares do Ecossistema Scar
  agent / llms       - Dossiê estruturado para agentes de IA (/llms.txt)
  contact            - Coordenadas diretas do autor (${portfolioInfo.name})
  clear              - Limpar buffer do terminal
  exit               - Fechar terminal`
          : `Scar-Cache CLI v7.2.1 Commands:
  scarcodec          - ScarCodec v7.2.1 & Paper 1 (C11/Metal/CUDA, .fits/.nc/.npy bench-file, 25 archives, 141.9 GB/s H100)
  scache             - Associative O(1) SCache (Δbytes = 0, .uscar v2 mmap & 49.0 µs 0x00 RAM wipe)
  mos                - Mixture of Scars (72.7B streaming in <= 2.40 GB VRAM & P_⊥lang cartridges)
  scarnative         - ScarNativeLM v6.0 (Tabula Rasa D4-LUT256 VQ4-STE, 26 WGSL Shaders & Dual-Tier O(1))
  pointscar          - PointScarFlow v1.0 (Continuous 3D OT Flow in 12 WGSL Shaders, 86.45 ms)
  aura / s1          - AURA / System One (Origin of 34.8 KB GradientScarMemory & Frontier Scouts)
  zenodo / papers    - Paper 1 DOI (10.5281/zenodo.25297999) + 10-Paper Series & 4 Frontiers (A–D) + Preprints
  projects           - List all ${projects.length} Scar Ecosystem pillars
  agent / llms       - Structured AI agent specification (/llms.txt)
  contact            - Direct author coordinates (${portfolioInfo.name})
  clear              - Clear terminal buffer
  exit               - Close terminal`,
      });
    } else if (lower === 'scarcodec' || lower === 'codec') {
      newLogs.push({
        type: 'output',
        text: isPt
          ? `[SCARCODEC v7.2.1 — RELEASE OFICIAL & PAPER 1 PUBLICADO (ZENODO v4.0.0 · DOI 10.5281/zenodo.25297999)]
  Stack Nativa:       C11/SIMD + Apple Metal Zero-Copy + NVIDIA CUDA (0 dependências externas · CI verde macOS + Linux)
  Teste em 60s:       scar-cli bench-file <.fits|.nc|.npy> · cmake --install + pkg-config (scar_codec.pc) · Guia EN/PT
  Corpus Auditado:    25 arquivos públicos SHA-256 (82,85 MB, 1992–2026: 16 Clássicos v2 + 9 Modernos v3)
  Busca O(1) mmap:    0,334 µs (eROSITA E8, CPU 1T) · 0,378 µs (Spitzer E8) · 100% NaN 2D preservado
  vs ZFP taxa fixa:   Menor RMSE em 7/8 Clássicos v2 e 8/8 Modernos v3 (54,6× menor pico JWST; 82,1×/157,2× eROSITA)
  Máscara / Vazamento: 0,000000 °C em NOAA v2.1 (vs. 40,0 °C ZFP taxa fixa) · SPERR aborta (SIGABRT) em 5/5 NaN bruto
  Vazão GPU:          141,9 GB/s H100 (decodificação 2D E8 kernel L2-hot) · 44,3 GB/s L4 (3D) · 521 MB/s Cod. / 5,25 GB/s Dec. (M2)
  Sismologia & LIGO:  Noto 2024 STA/LTA cos = 0,99809 (1º lugar) · LIGO O4a 6,23× menor erro float64 · Behrens–Scharf
  Limites Honestos:   SZ3/SPERR vencem em RMSE global/strict-L_∞ de campos suaves; ZFP (precisão fixa) e C-Blosc2 têm escopos próprios
  Reprodutibilidade:  v7.2.1 (21/21 gates · 47.393 asserções / 0 falhas · 1.290 símbolos DRY) | Paper 1 commit eb455b7`
          : `[SCARCODEC v7.2.1 — OFFICIAL RELEASE & PAPER 1 PUBLISHED (ZENODO v4.0.0 · DOI 10.5281/zenodo.25297999)]
  Native Stack:       C11/SIMD + Apple Metal Zero-Copy + NVIDIA CUDA (0 third-party deps · green macOS + Linux CI)
  Try in 60s:         scar-cli bench-file <.fits|.nc|.npy> · cmake --install + pkg-config (scar_codec.pc) · EN/PT Quickstart
  Audited Corpus:     25 SHA-256 public physical archives (82.85 MB, 1992–2026: 16 Classic v2 + 9 Modern v3)
  O(1) mmap Seek:     0.334 µs (eROSITA E8, 1T CPU) · 0.378 µs (Spitzer E8) · 100% raw 2D FITS NaN preserved
  vs ZFP fixed-rate:  Lower RMSE on 7/8 Classic v2 & 8/8 Modern v3 (54.6× lower JWST peak; 82.1×/157.2× eROSITA)
  Mask / Land Bleed:  0.000000 °C on NOAA v2.1 (vs. 40.0 °C ZFP fixed-rate) · SPERR aborts (SIGABRT) on 5/5 raw NaN
  GPU Throughput:     141.9 GB/s H100 (2D E8 L2-hot kernel-only) · 44.3 GB/s L4 (3D) · 521 MB/s Enc / 5.25 GB/s Dec (M2)
  Seismology & LIGO:  Noto 2024 STA/LTA cos = 0.99809 (#1 tested) · LIGO O4a 6.23× lower float64 error · Behrens–Scharf
  Scope & Limits:     SZ3/SPERR lead smooth-field global RMSE & strict-L_∞; ZFP fixed-accuracy & C-Blosc2 lead their own regimes
  Reproducibility:    v7.2.1 (21/21 gates · 47,393 assertions / 0 failures · 1,290 DRY symbols) | Paper 1 commit eb455b7`,
      });
    } else if (lower === 'scache') {
      newLogs.push({
        type: 'output',
        text: isPt
          ? `[SCACHE O(1) — MEMÓRIA ASSOCIATIVA CONSTANTE & .USCAR v2]
  Complexidade:       Estritamente O(1) em espaço (Δbytes = 0 conforme o horizonte T -> ∞)
  Roda Biortogonal:   ScarPhysicalSCacheO1 + drenagem RRR para cartuchos .uscar v2 mmap zero-copy
  Limpeza Cirúrgica:  Apagamento 0x00 em RAM mmap + CRC32 GF(2) em mediana de 49,0 µs (IQR 2,0 µs)
  Horizonte 50k:      4/4 falhas raras retidas em arena fixa vs. 0/4 em anel FIFO de 512 quadros`
          : `[SCACHE O(1) — CONSTANT ASSOCIATIVE MEMORY & .USCAR v2]
  Space Complexity:   Strict O(1) (Δbytes = 0 as sequence horizon T -> ∞)
  Biorthogonal Wheel: ScarPhysicalSCacheO1 + online RRR drainage into zero-copy mmap .uscar v2 cartridges
  Surgical Erasure:   0x00 RAM mmap overwrite + GF(2) CRC32 in 49.0 µs median (IQR 2.0 µs)
  50k Horizon Test:   4/4 rare faults retained in fixed arena vs. 0/4 for 512-frame FIFO ring`,
      });
    } else if (lower === 'mos') {
      newLogs.push({
        type: 'output',
        text: isPt
          ? `[MIXTURE OF SCARS (MoS) — DECOMPOSIÇÃO EM STREAMING]
  Pico VRAM 72,7B:    <= 2,40 GB nas 80 camadas do Qwen2.5-72B em GPU única de 16 GB
  Operador:           Equilibração 2^E + FWHT-64 + D4-LUT256 VQ4 / Gosset E8 + Cicatrizes residuais
  Benchmark Externo:  0,625 no Kaggle Name That LLM sob <= 2,2 GB VRAM (Golden-Slice + Tri-Compass)
  Repositório:        ${portfolioInfo.mosRepo}`
          : `[MIXTURE OF SCARS (MoS) — STREAMING DECOMPOSITION]
  72.7B Peak VRAM:    <= 2.40 GB across all 80 layers of Qwen2.5-72B on a single 16 GB GPU
  Operator:           2^E Equilibration + FWHT-64 + D4-LUT256 VQ4 / Gosset E8 + Residual Scars
  External Benchmark: 0.625 public score on Kaggle Name That LLM under <= 2.2 GB VRAM (Golden-Slice + Tri-Compass)
  Repository:         ${portfolioInfo.mosRepo}`,
      });
    } else if (lower === 'scarnative' || lower === 'vq4') {
      newLogs.push({
        type: 'output',
        text: isPt
          ? `[SCARNATIVE-LM v6.0 — ARQUITETURA TABULA RASA]
  Pré-treino:         100% do zero (passo t = 0, zero nn.Linear) em NVIDIA A100 via Chunkwise WY (12,63×)
  Operador Linear:    Shared-Stage D4-LUT256 VQ4-STE + Especialistas MoS Direcionais ReLU INT4
  Choque PTQ:         0,000000 KL no empacotamento binário · PPL held-out 1,395 vs. 1,583 FP16 Denso
  Cartuchos:          mos-digest Zero-SGD em páginas 4 KB HTTP 206 + Procrustes R_lang (PT/EN/ES/FR) + <abstain>
  Paridade WebGPU:    26 compute shaders WGSL 1.0 (cos > 0,99999)`
          : `[SCARNATIVE-LM v6.0 — TABULA RASA FOUNDATION ARCHITECTURE]
  Pretraining:        100% from scratch (step t = 0, zero nn.Linear) on NVIDIA A100 via Chunkwise WY (12.63×)
  Linear Operator:    Shared-Stage D4-LUT256 VQ4-STE + Directional ReLU INT4 MoS Scar Experts
  PTQ Packing Shock:  0.000000 KL on binary export · held-out PPL 1.395 vs. 1.583 Dense FP16
  Cartridges:         Zero-SGD mos-digest in 4 KB HTTP 206 pages + Procrustes R_lang (PT/EN/ES/FR) + <abstain>
  WebGPU Parity:      26 WGSL 1.0 compute shaders (cos > 0.99999)`,
      });
    } else if (lower === 'pointscar' || lower === 'pointscarflow' || lower === '3d') {
      newLogs.push({
        type: 'output',
        text: isPt
          ? `[POINTSCARFLOW v1.0 — FLUXO RETIFICADO 3D CONTÍNUO]
  Parâmetros:         11.852.614 (100% ScarNativeLinear, zero nn.Linear, zero catálogo 3D pré-definido)
  Shard Binário:      3,87 MiB (4.057.768 B) em D4-LUT256 VQ4-STE + INT4-STE
  Pipeline WebGPU:    12 shaders WGSL 1.0 · 86,45 ms mediana (4 passos de Euler, 1.024 pontos no Apple M2)
  Chamfer-L2:         0,0621 vs. 0,4663 esfera base (redução de 7,51×) · Cosseno PT/EN/ES/FR > 0,997`
          : `[POINTSCARFLOW v1.0 — CONTINUOUS 3D SCAR-NATIVE RECTIFIED FLOW]
  Parameters:         11,852,614 (100% ScarNativeLinear, zero nn.Linear, zero preset 3D catalog)
  Binary Shard:       3.87 MiB (4,057,768 B) D4-LUT256 VQ4-STE + INT4-STE
  WebGPU Pipeline:    12 custom WGSL 1.0 shaders · 86.45 ms median (4 Euler steps, 1,024 pts on Apple M2)
  Held-Out Chamfer:   0.0621 vs. 0.4663 sphere baseline (7.51× reduction) · PT/EN/ES/FR cosine > 0.997`,
      });
    } else if (lower === 'aura' || lower === 'system_one' || lower === 's1') {
      newLogs.push({
        type: 'output',
        text: isPt
          ? `[AURA / SYSTEM ONE — ORIGEM DO GRADIENTSCARMEMORY (34,8 KB)]
  Origem do SCache:   GradientScarMemory constante de 34,8 KB modulado por Surpresa = R_0 - V(s_0)
  Batedores:          Lookahead Ghost-Jump em lote (> 2.000 FPS) gravando cicatrizes de choque no SCache
  UniversalS1Agent:   0,23 ms P50 em CPU pura (~1,6M parâmetros, zero busca MCTS)
  Repositório:        ${portfolioInfo.auraRepo}`
          : `[AURA / SYSTEM ONE — ORIGIN OF GRADIENTSCARMEMORY (34.8 KB)]
  Birthplace:         Constant 34.8 KB GradientScarMemory modulated by Surprise = R_0 - V(s_0)
  Frontier Scouts:    Batched Ghost-Jump lookahead (> 2,000 FPS) feeding shock scars into SCache
  UniversalS1Agent:   0.23 ms P50 bare-CPU reflexive latency (~1.6M params, zero MCTS search)
  Repository:         ${portfolioInfo.auraRepo}`,
      });
    } else if (lower === 'zenodo' || lower === 'doi' || lower === 'papers') {
      newLogs.push({
        type: 'output',
        text: isPt
          ? `[PUBLICAÇÕES CIENTÍFICAS ZENODO & SÉRIE DE 10 PAPERS / 4 FRONTEIRAS (A–D)]
  Paper 0 (v1 Publicado · 17/dez/2026 | v2 Blindado pronto em d516e12):
    DOI: 10.5281/zenodo.25334547 (https://doi.org/10.5281/zenodo.25334547)
    Escopo: Operadores numéricos unificados em C11 (8 teoremas, DAZ-CLZ 2^E 0-ULP, Zona Morta H8 225/240 + E8-MultiShell, C^5\\C^6 & ψ'_hard, Cayley-Woodbury 43,6x + bypass 10^4, Behrens-Scharf exato, Tsallis-1.5 Bregman+slack & Top-1 0,39052429, CRC32 F_2 L>=5 B, Noble-8 128-bit)
  Paper 0.1 (Publicado · 16/dez/2026 · v1.0.0 | v2 Journal mapeado):
    DOI: 10.5281/zenodo.25308166 (https://doi.org/10.5281/zenodo.25308166)
    Escopo: Motor nativo C11 de streaming contínuo RAM O(1) (72,1 KiB, ΔRSS=0 B em T=10^7, 402,6 MiB/s, 7/12 AUROC, .uscar v2 mmap, commit 0a12018)
  Paper 1 (Publicado · 16/dez/2026 · v4.0.0) & Extensão 1b:
    DOI: 10.5281/zenodo.25297999 (https://doi.org/10.5281/zenodo.25297999)
    Escopo: ScarCodec v7.2.1 nativo C11/Metal/CUDA em 25 arquivos públicos de física (Paper 1 commit eb455b7; Arquivo de Software v7.2.0 DOI 10.5281/zenodo.25393860; Release v7.2.1 com bench-file .fits/.nc/.npy + pkg-config) + Paper 1b (E8-MultiShell 2-bit)
  Preprints Históricos de IA / MoS (v1.0 – v5.0):
    DOI: 10.5281/zenodo.24172784 (https://doi.org/10.5281/zenodo.24172784)
  7 Trilhas Independentes em Evolução (paper_latex/PAPER_ROADMAP.md):
    Paper 2a (IA Pós-Backprop MoS + SCache O(1), Waves 1–5 sm_80/89/120, Titan G4 96 GiB)
    Paper 2b (Operadores E8-MultiShell + INT4-B64 em Qwen3-32B no Mac M2 Pro 16 GB)
    Paper 3  (Cibersegurança Fail-Closed: Unlearning <1 ms Woodbury 0% colateral, AEAD off-FTL, DualPH, IDS Branch C, libFuzzer 100M+)
    Paper 4  (Fronteira A: Integradores Simpléticos Cayley+Dekker 96.600x vs RK4 + BW16 + Noble-8 128-bit)
    Paper 5  (Fronteira C: SCache Federado Comutativo & Unlearning Multi-Tenant Verificável)
    Paper 6  (Fronteira B: Co-Design Unified-Memory Metal bytesNoCopy/ICB + CUDA Dekker-WMMA & SZR6 v3 4D)
    Paper 7  (Fronteira D — 4ª Fronteira Teórica: Termodinâmica Bregman–Tsallis α∈(1,2] & Paisagens de Landau ψ_{τ,p}, p>=3)
  ORCID do Autor:     0009-0002-0030-5296`
          : `[ZENODO SCIENTIFIC RELEASES & 10-PAPER SERIES / 4 FRONTIERS (A–D)]
  Paper 0 (v1 Published · Dec 17, 2026 | v2 Hardened ready at d516e12):
    DOI: 10.5281/zenodo.25334547 (https://doi.org/10.5281/zenodo.25334547)
    Scope: Unified C11 finite-precision operators (8 theorems, DAZ-CLZ 2^E 0-ULP, H8 225/240 Dead-Zone + E8-MultiShell, C^5\\C^6 & ψ'_hard, Cayley-Woodbury 43.6x + 10^4 bypass, exact Behrens-Scharf, Tsallis-1.5 Bregman+slack & Top-1 0.39052429, F_2 CRC32 L>=5 B, 128-bit Noble-8)
  Paper 0.1 (Published · Dec 16, 2026 · v1.0.0 | Journal v2 mapped):
    DOI: 10.5281/zenodo.25308166 (https://doi.org/10.5281/zenodo.25308166)
    Scope: Native C11 Constant-RAM O(1) streaming engine (72.1 KiB, ΔRSS=0 B at T=10^7, 402.6 MiB/s, 7/12 AD AUROC, .uscar v2 mmap, commit 0a12018)
  Paper 1 (Published · Dec 16, 2026 · v4.0.0) & Paper 1b Extension:
    DOI: 10.5281/zenodo.25297999 (https://doi.org/10.5281/zenodo.25297999)
    Scope: Native C11/Metal/CUDA ScarCodec v7.2.1 across 25 public physical archives (Paper 1 commit eb455b7; Software Archive v7.2.0 DOI 10.5281/zenodo.25393860; Release v7.2.1 with .fits/.nc/.npy bench-file + pkg-config) + Paper 1b (2-bit E8-MultiShell)
  Historical AI / MoS Preprints (v1.0 – v5.0):
    DOI: 10.5281/zenodo.24172784 (https://doi.org/10.5281/zenodo.24172784)
  7 Independent Evolving Tracks (paper_latex/PAPER_ROADMAP.md):
    Paper 2a (Sovereign Post-Backprop AI MoS + O(1) SCache, Waves 1–5 sm_80/89/120, 96 GiB Blackwell G4)
    Paper 2b (External Qwen3-32B Operators: E8-MultiShell + INT4-B64 on 16 GB Mac M2 Pro)
    Paper 3  (Fail-Closed Cybersecurity: <1 ms Woodbury 0% collateral unlearning, off-FTL AEAD, DualPH, Branch C IDS, libFuzzer 100M+)
    Paper 4  (Frontier A: Symplectic Cayley+Dekker Integrators 96,600x vs RK4 + BW16 + 128-bit Noble-8)
    Paper 5  (Frontier C: Commutative Federated SCache & Verifiable Multi-Tenant Unlearning)
    Paper 6  (Frontier B: Unified-Memory Co-Design Metal bytesNoCopy/ICB + CUDA Dekker-WMMA & 4D SZR6 v3)
    Paper 7  (Frontier D — 4th Theoretical Frontier: Bregman–Tsallis α∈(1,2] Thermodynamics & Landau Potentials ψ_{τ,p}, p>=3)
  Author ORCID:       0009-0002-0030-5296`,
      });
    } else if (lower === 'projects' || lower === 'projetos') {
      const projList = projects.map((p) => `  - ${p.title}\n    ${p.specs}`).join('\n');
      newLogs.push({
        type: 'output',
        text: isPt
          ? `[PILARES DO ECOSSISTEMA SCAR (${projects.length})]\n${projList}`
          : `[SCAR ARCHITECTURE ECOSYSTEM PILLARS (${projects.length})]\n${projList}`,
      });
    } else if (lower === 'agent' || lower === 'agents' || lower === 'llms' || lower === 'llms.txt') {
      const t = visitorTelemetry.getData();
      newLogs.push({
        type: 'output',
        text: isPt
          ? `[SCAR-CACHE — DOSSIÊ PARA AGENTES DE IA]
  Autor:              ${portfolioInfo.name} (ORCID 0009-0002-0030-5296)
  Foco Principal:     ScarCodec v7.2.1 (C11/Metal/CUDA), SCache O(1), Mixture of Scars (MoS)
  Arquivos Canônicos: /llms.txt, /llms-full.txt & /painel/ (ou pressione Alt+A)
  Paper 1 DOI:        ${portfolioInfo.zenodoDoi}
  Telemetria:         ${t.humanViews.toLocaleString(locale)} Humanos · ${t.agentViews.toLocaleString(locale)} Agentes`
          : `[SCAR-CACHE — AI AGENT DOSSIER]
  Author:             ${portfolioInfo.name} (ORCID 0009-0002-0030-5296)
  Primary Focus:      ScarCodec v7.2.1 (C11/Metal/CUDA), O(1) SCache, Mixture of Scars (MoS)
  Canonical Files:    /llms.txt, /llms-full.txt & /painel/ (or press Alt+A)
  Paper 1 DOI:        ${portfolioInfo.zenodoDoi}
  Telemetry:          ${t.humanViews.toLocaleString(locale)} Humans · ${t.agentViews.toLocaleString(locale)} AI Agents`,
      });
    } else if (lower === 'contact' || lower === 'contato') {
      newLogs.push({
        type: 'output',
        text: isPt
          ? `[AUTORIA & CONTATO DIRETO]
  Autor:              ${portfolioInfo.name} (Byte-OD)
  ORCID:              https://orcid.org/0009-0002-0030-5296
  E-mail:             ${portfolioInfo.email}
  Painel Unificado:   https://byte-od.github.io/painel/
  Repositório MoS:    ${portfolioInfo.mosRepo}
  Repositório AURA:   ${portfolioInfo.auraRepo}
  LinkedIn:           ${portfolioInfo.linkedin}`
          : `[AUTHORSHIP & DIRECT CONTACT]
  Author:             ${portfolioInfo.name} (Byte-OD)
  ORCID:              https://orcid.org/0009-0002-0030-5296
  Email:              ${portfolioInfo.email}
  Unified Dashboard:  https://byte-od.github.io/painel/
  MoS Repository:     ${portfolioInfo.mosRepo}
  AURA Repository:    ${portfolioInfo.auraRepo}
  LinkedIn:           ${portfolioInfo.linkedin}`,
      });
    } else if (lower === 'clear' || lower === 'limpar') {
      setLogs([]);
      setInputVal('');
      return;
    } else if (lower === 'exit' || lower === 'quit' || lower === 'sair') {
      onClose();
      return;
    } else {
      newLogs.push({
        type: 'error',
        text: isPt
          ? `Comando não reconhecido: '${cmd}'. Digite 'help' para listar os comandos do Scar-Cache CLI.`
          : `Unrecognized command: '${cmd}'. Type 'help' to list Scar-Cache CLI commands.`,
      });
    }

    setLogs(newLogs.slice(-200));
    setInputVal('');
  };

  const copyEmail = async () => {
    try {
      await navigator.clipboard.writeText(portfolioInfo.email);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard fallback
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={lang === 'pt' ? 'Terminal interativo Scar-Cache' : 'Interactive Scar-Cache terminal'}
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-md animate-in fade-in duration-150"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="relative w-full max-w-3xl bg-zinc-950 border border-zinc-700 rounded-2xl shadow-2xl overflow-hidden flex flex-col h-[540px]">
        <div className="flex items-center justify-between px-4 py-3 bg-zinc-900/90 border-b border-zinc-800 select-none">
          <div className="flex items-center gap-2">
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={onClose}
                aria-label={lang === 'pt' ? 'Fechar terminal' : 'Close terminal'}
                className="w-3 h-3 rounded-full bg-red-500/80 hover:bg-red-400 transition-colors cursor-pointer"
                title={lang === 'pt' ? 'Fechar' : 'Close'}
              />
              <div className="w-3 h-3 rounded-full bg-yellow-500/80" />
              <div className="w-3 h-3 rounded-full bg-emerald-500/80" />
            </div>
            <span className="text-xs font-mono text-zinc-400 ml-2">
              julio_reis@scar-cache:~ (v7.2.1)
            </span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={copyEmail}
              className="text-[11px] font-mono text-zinc-400 hover:text-[#adff2f] flex items-center gap-1 px-2 py-0.5 rounded bg-zinc-800 border border-zinc-700 transition-colors cursor-pointer"
            >
              {copied ? <Check className="w-3 h-3 text-[#adff2f]" /> : <Copy className="w-3 h-3" />}
              <span>{copied ? (lang === 'pt' ? 'Copiado' : 'Copied') : (lang === 'pt' ? 'Copiar E-mail' : 'Copy Email')}</span>
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label={lang === 'pt' ? 'Fechar terminal' : 'Close terminal'}
              className="text-zinc-400 hover:text-white p-1 rounded hover:bg-zinc-800 transition-colors cursor-pointer"
              title={lang === 'pt' ? 'Fechar' : 'Close'}
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div ref={scrollRef} className="flex-1 p-4 overflow-y-auto font-mono text-xs space-y-2 select-text">
          {logs.map((log, i) => (
            <div
              key={i}
              className={`leading-relaxed whitespace-pre-wrap ${
                log.type === 'input'
                  ? 'text-white font-bold'
                  : log.type === 'system'
                  ? 'text-zinc-500'
                  : log.type === 'error'
                  ? 'text-red-400'
                  : 'text-[#adff2f]'
              }`}
            >
              {log.text}
            </div>
          ))}
        </div>

        <form onSubmit={handleCommand} className="flex items-center gap-2 p-3 bg-zinc-900 border-t border-zinc-800">
          <span className="text-[#adff2f] font-mono text-sm pl-2">❯</span>
          <input
            ref={inputRef}
            type="text"
            maxLength={600}
            value={inputVal}
            onChange={(e) => setInputVal(e.target.value)}
            aria-label={lang === 'pt' ? 'Comando do terminal' : 'Terminal command'}
            placeholder={
              lang === 'pt'
                ? "Digite 'scarcodec', 'scache', 'mos', 'zenodo', 'projects' ou 'help'..."
                : "Type 'scarcodec', 'scache', 'mos', 'zenodo', 'projects', or 'help'..."
            }
            className="flex-1 bg-transparent font-mono text-xs text-white placeholder-zinc-600 focus:outline-hidden"
          />
          <button
            type="submit"
            aria-label={lang === 'pt' ? 'Executar comando' : 'Run command'}
            className="p-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-300 hover:text-white transition-colors cursor-pointer"
          >
            <Send className="w-3.5 h-3.5" />
          </button>
        </form>
      </div>
    </div>
  );
};
