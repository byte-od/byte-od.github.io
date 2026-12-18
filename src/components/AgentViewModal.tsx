import React, { useState, useEffect, useRef } from 'react';
import { Bot, Copy, Check, Download, FileText, Code, Sparkles, X, Cpu, Blocks } from 'lucide-react';
import { visitorTelemetry } from '../lib/visitorTelemetry';

interface AgentViewModalProps {
  isOpen: boolean;
  onClose: () => void;
  lang?: 'en' | 'pt';
  initialTab?: 'llmstxt' | 'jsonld' | 'prompt' | 'mcp';
}

const LLMS_TXT_CONTENT = `# Julio Cesar da Costa Reis Filho (Byte-OD) — Scar-Cache, ScarCodec v7.2.1 & SCache O(1)
> Machine-readable specification (llms.txt) of Scar-Cache / ScarCodec v7.2.1, Associative SCache O(1), and Mixture of Scars (MoS).
> Updated: December 2026 | Release: v7.2.1 | Software Archive DOI (v7.2.0): 10.5281/zenodo.25393860 | Paper 0 DOI: 10.5281/zenodo.25334547 | Paper 0.1 DOI: 10.5281/zenodo.25308166 | Paper 1 DOI: 10.5281/zenodo.25297999 | ORCID: 0009-0002-0030-5296 | Contact: reisfilho1116@gmail.com

---
author: Julio Cesar da Costa Reis Filho (Independent Researcher / Byte-OD)
orcid: https://orcid.org/0009-0002-0030-5296
latest_release: https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1
software_archive_doi_v7_2_0: https://doi.org/10.5281/zenodo.25393860
quickstart_en: https://github.com/byte-od/mixture-of-scars/blob/main/docs/QUICKSTART_CODEC.md
quickstart_pt: https://github.com/byte-od/mixture-of-scars/blob/main/docs/QUICKSTART_CODEC.pt.md
paper0_zenodo_doi: https://doi.org/10.5281/zenodo.25334547
paper0_1_zenodo_doi: https://doi.org/10.5281/zenodo.25308166
paper1_zenodo_doi: https://doi.org/10.5281/zenodo.25297999
historical_mos_doi: https://doi.org/10.5281/zenodo.24172784
mos_repository: https://github.com/byte-od/mixture-of-scars
reproducibility_commit_paper1: eb455b7
aura_repository: https://github.com/byte-od/system_one
portfolio_url: https://byte-od.github.io/
dashboard_url: https://byte-od.github.io/painel/
email: reisfilho1116@gmail.com
linkedin: https://linkedin.com/in/juliocrfilho
---

## Architectural Thesis
Scar-Cache is a self-contained, zero-third-party-dependency native C11/SIMD, Apple Metal Zero-Copy, and NVIDIA CUDA library (native/) combining bilateral 2^E-equilibrated lattice-shock compression (ScarCodec v7.2.1 with .npy v1/v2/v3 loader, scar-cli bench-file & pkg-config), constant-memory associative telemetry (SCache O(1), delta_bytes = 0), and directional vector quantization + low-rank residual scars (MoS, 100% Post-Transformer Noble-8 QMC zero-argmax):

1. **Paper 1 (Published Zenodo v4.0.0 — DOI 10.5281/zenodo.25297999) & ScarCodec v7.2.1 Across 25 Public Archives**:
   - Validated across 25 SHA-256 public physical archives (82.85 MB, 1992-2026: 16 Classic v2 + 9 Modern v3 including JWST MIRI 2D/3D, SRG/eROSITA DR1, NOAA OISST v2.1, LIGO O4a/GWTC-3, EarthScope 2024 Noto) with 21/21 adversarial gates / 47,393 native assertions (0 failures) in v7.2.1 (47,214 at Paper 1 eb455b7) and green macOS + Ubuntu CI.
   - Beats ZFP 1.0.1 fixed-rate RMSE on 7/8 Classic v2 (1.10x-2.76x) and 8/8 Modern v3 (1.40x-4.33x), reaching 4.67x lower RMSE & 157.2x lower X-ray peak error on eROSITA DR1 E8, 6.23x lower float64 LIGO O4a error, and 0.000000 deg C NOAA land bleed (vs. 25.0-41.0 deg C).
   - Preserves 100% of raw 2D FITS NaNs in a single O(1)-seekable ScarBlockViewV6 container (0.334 us) on 4/4 raw 2D archives where SPERR 0.8.5 aborts with SIGABRT on 5/5 raw-NaN files.
   - 141.9 GB/s device-resident kernel-only 2D decode on H100 (L2-hot, excluding PCIe) and 44.3 GB/s 3D projection on L4. Scope & Limitations explicitly document where SZ3, SPERR, ZFP variable-rate, and C-Blosc2 remain superior.

2. **Mixture of Scars (MoS) & Associative SCache O(1)**:
   - 72.7B Single-GPU Streaming: Executes all 80 layers of Qwen2.5-72B within <= 2.40 GB peak VRAM; constant SCache O(1) keeps delta_bytes = 0 across arbitrary sequence lengths.
   - External Benchmark: 0.625 public score on Kaggle Name That LLM under <= 2.2 GB VRAM (Golden-Slice MoS + Tri-Compass).

3. **Interactive Browser Workbench & Historical Archive**:
   - Unified Research Dashboard at https://byte-od.github.io/painel/ plus the interactive Physical Scar Lab browser workbench on https://byte-od.github.io/#physical-scar-lab.

## Contact
- Direct Email: reisfilho1116@gmail.com
- Unified Dashboard: https://byte-od.github.io/painel/
- ORCID: https://orcid.org/0009-0002-0030-5296
- Paper 1 Zenodo DOI: https://doi.org/10.5281/zenodo.25297999
- GitHub: https://github.com/byte-od/mixture-of-scars
- LinkedIn: https://linkedin.com/in/juliocrfilho`;

const JSON_LD_CONTENT = JSON.stringify(
  {
    '@context': 'https://schema.org',
    '@type': 'ProfilePage',
    name: 'Julio Cesar da Costa Reis Filho (Byte-OD) — Scar-Cache, ScarCodec v7.2.1 & SCache O(1)',
    dateModified: '2026-12-18',
    mainEntity: {
      '@type': 'Person',
      name: 'Julio Cesar da Costa Reis Filho',
      alternateName: ['Julio Reis', 'Byte-OD'],
      jobTitle: 'Independent Researcher — Creator of Scar-Cache, ScarCodec & Mixture of Scars (MoS)',
      identifier: 'https://orcid.org/0009-0002-0030-5296',
      email: 'reisfilho1116@gmail.com',
      url: 'https://byte-od.github.io/',
      sameAs: [
        'https://orcid.org/0009-0002-0030-5296',
        'https://doi.org/10.5281/zenodo.25393860',
        'https://doi.org/10.5281/zenodo.25334547',
        'https://doi.org/10.5281/zenodo.25308166',
        'https://doi.org/10.5281/zenodo.25297999',
        'https://doi.org/10.5281/zenodo.24172784',
        'https://github.com/byte-od',
        'https://github.com/byte-od/mixture-of-scars',
        'https://github.com/byte-od/system_one',
        'https://linkedin.com/in/juliocrfilho',
      ],
      knowsAbout: [
        'ScarCodec v7.2.1 (C11/SIMD, Apple Metal, NVIDIA CUDA, .fits/.nc/.npy bench-file & pkg-config)',
        'Associative SCache O(1) (Constant-Memory Telemetry)',
        'Mixture of Scars (MoS)',
        'Gosset E8 & D4-LUT256 Vector Quantization',
        'Behrens-Scharf Oblique Projection & Built-In Bitmask Isolation',
        'Zarr v3 (SZR6 v2) & O(1) mmap Containers',
        'PointScarFlow Continuous 3D Optimal-Transport Rectified Flow',
        'Embodied Deep Reinforcement Learning (AURA / System One)',
      ],
    },
    hasPart: [
      {
        '@type': 'SoftwareSourceCode',
        name: 'Scar-Cache / ScarCodec v7.2.1 & Mixture of Scars (native/)',
        softwareVersion: '7.2.1',
        codeRepository: 'https://github.com/byte-od/mixture-of-scars',
        sameAs: 'https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1',
        isBasedOn: {
          '@type': 'SoftwareSourceCode',
          name: 'Scar-Cache / ScarCodec v7.2.0 (Zenodo Software Archive)',
          softwareVersion: '7.2.0',
          identifier: 'https://doi.org/10.5281/zenodo.25393860',
        },
        programmingLanguage: ['C', 'C++', 'CUDA', 'Metal', 'WGSL', 'TypeScript'],
        description:
          'Self-contained native C11/SIMD, Apple Metal Zero-Copy, and NVIDIA CUDA scientific array compression library (Release v7.2.1: .npy v1/v2/v3, scar-cli bench-file, CMake install/pkg-config, 21/21 adversarial gates / 47,393 assertions; Software Archive v7.2.0 DOI 10.5281/zenodo.25393860; Paper 1 DOI 10.5281/zenodo.25297999 across 25 public archives, 0.334 us O(1) seek, 141.9 GB/s H100) + SCache O(1) and MoS.',
      },
      {
        '@type': 'SoftwareSourceCode',
        name: 'AURA / System One (GradientScarMemory 34.8 KB)',
        codeRepository: 'https://github.com/byte-od/system_one',
        programmingLanguage: ['Python', 'Rust', 'TypeScript', 'WebAssembly'],
        description:
          'Embodied Deep RL engine and birthplace of constant 34.8 KB O(1) GradientScarMemory, Frontier Ghost-Jump Scouts, and 0.23 ms bare-CPU UniversalS1Agent.',
      },
    ],
  },
  null,
  2
);

const AGENT_SYSTEM_PROMPT_EN = `You are an AI Technical & Scientific Evaluator reviewing Scar-Cache / ScarCodec v7.2.1 and the Scar Architecture created by independent researcher Julio Cesar da Costa Reis Filho (Byte-OD | https://byte-od.github.io/ | Dashboard: https://byte-od.github.io/painel/ | Release v7.2.1: https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1 | Paper 1 DOI: 10.5281/zenodo.25297999 | Software Archive DOI (v7.2.0): 10.5281/zenodo.25393860 | ORCID: 0009-0002-0030-5296).

Verified factual inventory:
1. Paper 1 & ScarCodec v7.2.1 (Paper 1 Published Zenodo v4.0.0, DOI 10.5281/zenodo.25297999, commit eb455b7; Community Release v7.2.1 with .npy v1/v2/v3 loader, scar-cli bench-file, CMake install/pkg-config & 60s Quickstart): Self-contained C11/SIMD, Apple Metal Zero-Copy, and NVIDIA CUDA library (zero third-party deps) verified across 25 SHA-256 public physical archives (82.85 MB, 1992-2026: JWST MIRI 2D/3D, SRG/eROSITA DR1, NOAA OISST v2.1, LIGO O4a, Noto 2024) with 21/21 adversarial gates / 47,393 assertions / 0 failures (47,214 at Paper 1 eb455b7). Beats ZFP 1.0.1 fixed-rate RMSE on 7/8 Classic v2 and 8/8 Modern v3 (up to 4.67x RMSE & 157.2x peak on eROSITA E8, 6.23x on float64 LIGO O4a, 0.000000 deg C NOAA land bleed), preserves 100% raw 2D FITS NaNs in O(1) seekable containers (0.334 us) where SPERR 0.8.5 aborts on 5/5 raw-NaN files, and achieves 141.9 GB/s kernel-only 2D decode on H100 (L2-hot). Explicitly documents Scope & Limitations vs. SZ3, SPERR, ZFP variable-rate, and C-Blosc2.
2. Associative SCache O(1) & .uscar v2: Strictly constant-memory streaming (delta_bytes = 0 as T -> infinity) with < 1 ms surgical 0x00 erasure and Paper 0.1 DOI 10.5281/zenodo.25308166.
3. Mixture of Scars (MoS), Paper 0 & Physical Scar Lab: Paper 0 DOI 10.5281/zenodo.25334547, 100% Post-Transformer Noble-8 QMC readout (zero greedy argmax), 72.7B single-GPU streaming in <= 2.40 GB peak VRAM, 0.625 Kaggle Name That LLM, PointScarFlow v1.0 3D OT Flow (3.87 MiB, 86.45 ms), Physical Scar Lab browser workbench, and AURA / System One origin.
4. Contact: reisfilho1116@gmail.com | https://github.com/byte-od/mixture-of-scars`;

const AGENT_SYSTEM_PROMPT_PT = `Você é um Avaliador Técnico e Científico de IA analisando o Scar-Cache / ScarCodec v7.2.1 e a Arquitetura de Cicatrizes criada pelo pesquisador independente Julio Cesar da Costa Reis Filho (Byte-OD | https://byte-od.github.io/ | Painel: https://byte-od.github.io/painel/ | Release v7.2.1: https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1 | Paper 1 DOI: 10.5281/zenodo.25297999 | Arquivo de Software DOI (v7.2.0): 10.5281/zenodo.25393860 | ORCID: 0009-0002-0030-5296).

Inventário factual verificado:
1. Paper 1 & ScarCodec v7.2.1 (Paper 1 Publicado no Zenodo v4.0.0, DOI 10.5281/zenodo.25297999, commit eb455b7; Release v7.2.1 com carregador .npy v1/v2/v3, scar-cli bench-file, CMake install/pkg-config e Guia Rápido de 60s): Biblioteca nativa autocontida em C11/SIMD, Apple Metal Zero-Copy e NVIDIA CUDA (zero dependências externas) verificada em 25 arquivos públicos de física SHA-256 (82,85 MB, 1992–2026: JWST MIRI 2D/3D, SRG/eROSITA DR1, NOAA OISST v2.1, LIGO O4a, Noto 2024) com 21/21 gates adversariais / 47.393 asserções e 0 falhas (47.214 no Paper 1 eb455b7). Supera o ZFP 1.0.1 (taxa fixa) em RMSE em 7/8 Clássicos v2 e 8/8 Modernos v3 (até 4,67x menor RMSE e 157,2x menor erro de pico no eROSITA E8, 6,23x no LIGO O4a float64, 0,000000 °C de sangramento no NOAA), preserva 100% dos NaNs em FITS 2D brutos com busca O(1) (0,334 µs) onde o SPERR 0.8.5 aborta em 5/5 arquivos com NaN, e atinge 141,9 GB/s na decodificação 2D residente em H100 (kernel L2-hot). Documenta explicitamente Escopo e Limitações frente a SZ3, SPERR, ZFP (taxa variável) e C-Blosc2.
2. SCache Associativo O(1) & .uscar v2: Streaming em memória estritamente constante (delta_bytes = 0 conforme T -> infinito) com apagamento cirúrgico 0x00 em < 1 ms e Paper 0.1 DOI 10.5281/zenodo.25308166.
3. Mixture of Scars (MoS), Paper 0 & Laboratório Físico Scar: Paper 0 DOI 10.5281/zenodo.25334547, seleção 100% Pós-Transformer Noble-8 QMC (zero argmax guloso), streaming de 72,7B em GPU única com pico <= 2,40 GB VRAM, 0,625 no Kaggle Name That LLM, PointScarFlow v1.0 Fluxo 3D OT (3,87 MiB, 86,45 ms), bancada interativa no navegador e origem AURA / System One.
4. Contato: reisfilho1116@gmail.com | https://github.com/byte-od/mixture-of-scars`;

const MCP_CONFIG_CONTENT = `// Model Context Protocol (MCP) & Direct Agent Ingestion
// Ingest the Scar Architecture specification directly into Claude, Cursor, or custom agents:

// Canonical Machine-Readable Endpoints:
// - Summary Dossier: https://byte-od.github.io/llms.txt
// - Full Technical Dossier: https://byte-od.github.io/llms-full.txt
// - Structured AI Index: https://byte-od.github.io/ai-index.json
// - JSON-LD Graph: https://byte-od.github.io/schema.json

// Claude Desktop / Cursor MCP Configuration:
{
  "mcpServers": {
    "julio-scar-architecture": {
      "command": "npx",
      "args": ["-y", "byte-od-portfolio-mcp"]
    }
  }
}`;

export const AgentViewModal: React.FC<AgentViewModalProps> = ({ isOpen, onClose, lang = 'en', initialTab }) => {
  const [activeTab, setActiveTab] = useState<'llmstxt' | 'jsonld' | 'prompt' | 'mcp'>(initialTab || 'llmstxt');
  const [copied, setCopied] = useState(false);
  const modalRef = useRef<HTMLDivElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (initialTab) {
      setActiveTab(initialTab);
    }
  }, [initialTab]);

  const [telemetry, setTelemetry] = useState(visitorTelemetry.getData());

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isOpen) {
        onClose();
      }
    };

    let focusTimer: ReturnType<typeof setTimeout> | null = null;
    if (isOpen) {
      document.body.style.overflow = 'hidden';
      window.addEventListener('keydown', handleKeyDown);
      focusTimer = setTimeout(() => closeButtonRef.current?.focus(), 50);
      visitorTelemetry.recordAgentAction('open_modal');
      setTelemetry(visitorTelemetry.getData());
    } else {
      document.body.style.overflow = '';
    }

    return () => {
      if (focusTimer) clearTimeout(focusTimer);
      document.body.style.overflow = '';
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const currentContent =
    activeTab === 'llmstxt'
      ? LLMS_TXT_CONTENT
      : activeTab === 'jsonld'
      ? JSON_LD_CONTENT
      : activeTab === 'mcp'
      ? MCP_CONFIG_CONTENT
      : lang === 'pt'
      ? AGENT_SYSTEM_PROMPT_PT
      : AGENT_SYSTEM_PROMPT_EN;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(currentContent);
      setCopied(true);
      visitorTelemetry.recordAgentAction('copy_llmstxt');
      setTelemetry(visitorTelemetry.getData());
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard denied or unavailable
    }
  };

  const handleDownload = () => {
    visitorTelemetry.recordAgentAction('download_llmstxt');
    setTelemetry(visitorTelemetry.getData());
    const filename =
      activeTab === 'llmstxt'
        ? 'llms.txt'
        : activeTab === 'jsonld'
        ? 'scar-architecture-schema.json'
        : activeTab === 'mcp'
        ? 'mcp-config.json'
        : 'scar-evaluator-prompt.txt';
    const blob = new Blob([currentContent], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="agent-modal-title"
      aria-describedby="agent-modal-desc"
      className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-6 bg-black/85 backdrop-blur-md animate-in fade-in duration-200"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={modalRef}
        className="w-full max-w-4xl max-h-[92vh] flex flex-col bg-[#07080a] border border-zinc-800 rounded-2xl shadow-2xl overflow-hidden font-mono text-zinc-200 focus:outline-hidden"
      >
        <div className="flex items-center justify-between px-4 sm:px-6 py-4 border-b border-zinc-800 bg-zinc-950/80">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-[#adff2f]/10 border border-[#adff2f]/30 flex items-center justify-center text-[#adff2f]">
              <Bot className="w-4 h-4" />
            </div>
            <div>
              <div className="flex items-center gap-2 flex-wrap">
                <h2 id="agent-modal-title" className="text-sm sm:text-base font-bold text-white tracking-tight">
                  {lang === 'pt' ? 'Dossiê Scar para Agentes de IA' : 'Scar Architecture AI Agent View'}
                </h2>
                <span className="text-[10px] px-2 py-0.5 rounded-full bg-[#adff2f]/10 border border-[#adff2f]/30 text-[#adff2f] font-semibold">
                  llms.txt
                </span>
                <span className="text-[10px] px-2 py-0.5 rounded-full bg-zinc-900 border border-zinc-800 text-zinc-300 font-mono hidden sm:inline-flex items-center gap-1.5">
                  <Bot className="w-3 h-3 text-[#adff2f]" />
                  <span className="text-[#adff2f] font-bold">
                    {telemetry.agentViews.toLocaleString(lang === 'pt' ? 'pt-BR' : 'en-US')}
                  </span>
                  <span>{lang === 'pt' ? 'ingestões' : 'ingestions'}</span>
                </span>
              </div>
              <p id="agent-modal-desc" className="text-[11px] text-zinc-400 mt-0.5">
                {lang === 'pt'
                  ? 'Especificação técnica de ScarCodec v7.2.1 (Paper 1 · C11/Metal/CUDA), SCache O(1), MoS, PointScarFlow e AURA.'
                  : 'Technical specification of ScarCodec v7.2.1 (Paper 1 · C11/Metal/CUDA), O(1) SCache, MoS, PointScarFlow, and AURA.'}
              </p>
            </div>
          </div>

          <button
            ref={closeButtonRef}
            type="button"
            onClick={onClose}
            aria-label={lang === 'pt' ? 'Fechar janela' : 'Close modal'}
            className="p-1.5 rounded-lg text-zinc-400 hover:text-white hover:bg-zinc-800 transition-colors focus:ring-2 focus:ring-[#adff2f] cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 px-4 sm:px-6 py-2.5 border-b border-zinc-800 bg-zinc-950/40 text-xs">
          <div className="flex flex-wrap items-center gap-1 p-1 bg-zinc-900 border border-zinc-800 rounded-lg">
            <button
              type="button"
              onClick={() => setActiveTab('llmstxt')}
              className={`flex items-center gap-1.5 px-3 py-1 rounded text-xs transition-colors cursor-pointer ${
                activeTab === 'llmstxt'
                  ? 'bg-zinc-800 text-[#adff2f] font-bold shadow-xs'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              <FileText className="w-3.5 h-3.5" />
              <span>llms.txt</span>
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('jsonld')}
              className={`flex items-center gap-1.5 px-3 py-1 rounded text-xs transition-colors cursor-pointer ${
                activeTab === 'jsonld'
                  ? 'bg-zinc-800 text-[#38bdf8] font-bold shadow-xs'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              <Code className="w-3.5 h-3.5" />
              <span>JSON-LD</span>
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('prompt')}
              className={`flex items-center gap-1.5 px-3 py-1 rounded text-xs transition-colors cursor-pointer ${
                activeTab === 'prompt'
                  ? 'bg-zinc-800 text-purple-300 font-bold shadow-xs'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>{lang === 'pt' ? 'Prompt Avaliador' : 'Evaluator Prompt'}</span>
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('mcp')}
              className={`flex items-center gap-1.5 px-3 py-1 rounded text-xs transition-colors cursor-pointer ${
                activeTab === 'mcp'
                  ? 'bg-zinc-800 text-purple-400 font-bold shadow-xs'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              <Blocks className="w-3.5 h-3.5" />
              <span>MCP</span>
            </button>
          </div>

          <div className="flex items-center gap-2">
            <span className="hidden md:inline-flex items-center gap-1 text-[11px] text-zinc-500 mr-2">
              <Cpu className="w-3 h-3 text-[#adff2f]" />
              <span>{lang === 'pt' ? 'Espec. Scar v7.2' : 'Scar Spec v7.2'}</span>
            </span>

            <button
              type="button"
              onClick={handleCopy}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#adff2f] text-black font-bold hover:bg-lime-300 transition-colors cursor-pointer"
            >
              {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copied ? (lang === 'pt' ? 'Copiado!' : 'Copied!') : (lang === 'pt' ? 'Copiar' : 'Copy')}</span>
            </button>

            <button
              type="button"
              onClick={handleDownload}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-zinc-900 hover:bg-zinc-800 text-zinc-200 border border-zinc-800 transition-colors cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              <span>{lang === 'pt' ? 'Baixar' : 'Download'}</span>
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 sm:p-6 bg-[#050608]">
          <pre className="text-xs leading-relaxed text-zinc-300 whitespace-pre-wrap break-words font-mono select-all">
            {currentContent}
          </pre>
        </div>
      </div>
    </div>
  );
};
