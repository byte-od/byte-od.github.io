import React, { useState, useEffect } from 'react';
import { Navbar } from './components/Navbar';
import { ProjectShowcase } from './components/ProjectShowcase';
import { FaqSection } from './components/FaqSection';
import { ContactPromptConsole } from './components/ContactPromptConsole';
import { TerminalModal } from './components/TerminalModal';
import { AgentViewModal } from './components/AgentViewModal';
import { VisitorTelemetryBadge } from './components/VisitorTelemetryBadge';
import { HostIntegrityBanner } from './components/HostIntegrityBanner';
import { PortfolioAgentWidget } from './components/PortfolioAgentWidget';
import { PhysicalScarLab } from './components/PhysicalScarLab';
import { UnifiedResearchDashboard } from './components/UnifiedResearchDashboard';

const ENABLE_JARVIS_WIDGET = false;
import {
  Github,
  Mail,
  Linkedin,
  ExternalLink,
  Terminal,
  Radio,
  Bot,
  Blocks,
  PlayCircle,
  Sparkles,
  FileText,
} from 'lucide-react';

export default function App() {
  const [lang, setLang] = useState<'en' | 'pt'>(() => {
    if (typeof navigator !== 'undefined' && navigator.language?.toLowerCase().startsWith('pt')) {
      return 'pt';
    }
    return 'en';
  });
  const [isTerminalOpen, setIsTerminalOpen] = useState<boolean>(false);
  const [isAgentModalOpen, setIsAgentModalOpen] = useState<boolean>(false);
  const [agentModalInitialTab, setAgentModalInitialTab] = useState<'llmstxt' | 'jsonld' | 'prompt' | 'mcp'>('llmstxt');

  useEffect(() => {
    document.documentElement.lang = lang === 'pt' ? 'pt-BR' : 'en';
  }, [lang]);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.altKey && (e.key === 'a' || e.key === 'A')) || (e.ctrlKey && e.shiftKey && (e.key === 'a' || e.key === 'A'))) {
        e.preventDefault();
        setIsAgentModalOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  return (
    <div className="min-h-screen bg-[#07080a] text-zinc-100 selection:bg-[#adff2f] selection:text-black">
      {/* Host Integrity Banner (renders only on unauthorized mirrors) */}
      <HostIntegrityBanner lang={lang} />

      {/* Subtle Background Grid Texture */}
      <div className="fixed inset-0 pointer-events-none bg-grid-pattern opacity-40 z-0" />

      {/* Navigation */}
      <Navbar
        lang={lang}
        setLang={setLang}
        onOpenTerminal={() => setIsTerminalOpen(true)}
        onOpenAgentView={() => setIsAgentModalOpen(true)}
      />

      {/* Main Content */}
      <main className="relative z-10 pt-28 pb-24 px-6 lg:px-12 max-w-7xl mx-auto space-y-28">
        {/* HERO / OVERVIEW SECTION */}
        <section id="overview" className="pt-6 pb-8 scroll-mt-24">
          <div className="flex items-center gap-2.5 text-xs font-mono text-zinc-400 mb-6 flex-wrap">
            <span className="text-[#adff2f] font-bold">
              {lang === 'pt'
                ? 'SCAR-CACHE · SCARCODEC v7.2.1 & SCACHE O(1) · 100% NATIVO C11 / METAL / CUDA'
                : 'SCAR-CACHE · SCARCODEC v7.2.1 & O(1) SCACHE · 100% NATIVE C11 / METAL / CUDA'}
            </span>
            <span aria-hidden="true">·</span>
            <a
              href="https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1"
              target="_blank"
              rel="noopener noreferrer"
              className="text-amber-300 hover:underline font-semibold"
            >
              Release v7.2.1
            </a>
            <span aria-hidden="true">·</span>
            <a
              href="https://doi.org/10.5281/zenodo.25393860"
              target="_blank"
              rel="noopener noreferrer"
              className="text-zinc-300 hover:text-white hover:underline"
            >
              {lang === 'pt' ? 'DOI de Software (v7.2.0)' : 'Software DOI (v7.2.0)'}
            </a>
            <span aria-hidden="true">·</span>
            <a
              href="https://doi.org/10.5281/zenodo.25334547"
              target="_blank"
              rel="noopener noreferrer"
              className="text-violet-400 hover:underline"
            >
              Paper 0 DOI 10.5281/zenodo.25334547
            </a>
            <span aria-hidden="true">·</span>
            <a
              href="https://doi.org/10.5281/zenodo.25308166"
              target="_blank"
              rel="noopener noreferrer"
              className="text-emerald-400 hover:underline"
            >
              Paper 0.1 DOI 10.5281/zenodo.25308166
            </a>
            <span aria-hidden="true">·</span>
            <a
              href="https://doi.org/10.5281/zenodo.25297999"
              target="_blank"
              rel="noopener noreferrer"
              className="text-[#38bdf8] hover:underline"
            >
              Paper 1 DOI 10.5281/zenodo.25297999
            </a>
            <span aria-hidden="true">·</span>
            <a
              href="https://orcid.org/0009-0002-0030-5296"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-white"
            >
              ORCID 0009-0002-0030-5296
            </a>
            <span aria-hidden="true">·</span>
            <VisitorTelemetryBadge
              lang={lang}
              onOpenAgentModal={() => setIsAgentModalOpen(true)}
            />
          </div>

          <div className="space-y-4 mb-6">
            <p className="text-xs sm:text-sm font-mono uppercase tracking-widest text-[#38bdf8]">
              {lang === 'pt'
                ? 'Julio Cesar da Costa Reis Filho · Pesquisador Independente (Byte-OD)'
                : 'Julio Cesar da Costa Reis Filho · Independent Researcher (Byte-OD)'}
            </p>
            <h1 className="text-3xl sm:text-5xl lg:text-6xl font-black tracking-tight text-white leading-[1.08] max-w-5xl">
              {lang === 'pt'
                ? 'Scar-Cache & ScarCodec: Compressão Científica O(1), Isolamento Nativo de Máscaras e Memória Constante.'
                : 'Scar-Cache & ScarCodec: O(1) Scientific Compression, Built-In Bitmask Isolation & Constant Memory.'}
            </h1>
          </div>

          <div className="max-w-3xl border-l-2 border-[#adff2f]/60 pl-6 my-7">
            <p className="text-base sm:text-lg text-zinc-300 leading-relaxed font-sans">
              {lang === 'pt'
                ? 'Biblioteca 100% nativa em C11/SIMD, Apple Metal Zero-Copy e NVIDIA CUDA com zero dependências de terceiros: compressão bilateral 2^E com reticulados Gosset E8 e D4/F4 (SC2DSCAR v2/v3, SCARNDv1 3D, SZR6 v2 Zarr v3), acesso aleatório O(1) via mmap, pré-condicionamento oblíquo Behrens–Scharf e telemetria SCache O(1) (Δbytes = 0) validados em 25 arquivos públicos de observatórios e sensores (82,85 MB, 1992–2026).'
                : 'Self-contained native C11/SIMD, Apple Metal Zero-Copy, and NVIDIA CUDA library with zero third-party runtime dependencies: bilateral 2^E lattice-shock compression over Gosset E8 and D4/F4 (SC2DSCAR v2/v3, 3D SCARNDv1, 14-dtype SZR6 v2 Zarr v3), O(1) mmap row-strip gather, Behrens–Scharf oblique pre-conditioning, and constant-memory O(1) SCache (Δbytes = 0), validated across 25 SHA-256 public physical archives (82.85 MB, 1992–2026).'}
            </p>
          </div>

          {/* 4 Verified Native Scar-Cache Proof Metrics (Paper 1 eb455b7 + Release v7.2.1) */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-6 py-6 border-y border-zinc-800/80 my-8">
            <div>
              <div className="text-3xl font-bold font-mono text-[#adff2f] tabular-nums">
                {lang === 'pt' ? '0,334 µs' : '0.334 µs'}
              </div>
              <div className="text-xs text-zinc-400 mt-1">
                {lang === 'pt'
                  ? 'Busca O(1) 1×64 mmap (CPU 1T · eROSITA E8)'
                  : 'O(1) 1×64 mmap Seek (1T CPU · eROSITA E8)'}
              </div>
            </div>
            <div>
              <div className="text-3xl font-bold font-mono text-[#38bdf8] tabular-nums">
                {lang === 'pt' ? '141,9 GB/s' : '141.9 GB/s'}
              </div>
              <div className="text-xs text-zinc-400 mt-1">
                {lang === 'pt'
                  ? 'Decodificação 2D CUDA H100 (kernel L2-hot)'
                  : 'H100 CUDA 2D Decode (L2-hot kernel-only)'}
              </div>
            </div>
            <div>
              <div className="text-3xl font-bold font-mono text-emerald-400 tabular-nums">
                {lang === 'pt' ? '0,000 °C' : '0.000 °C'}
              </div>
              <div className="text-xs text-zinc-400 mt-1">
                {lang === 'pt'
                  ? 'Sangramento NOAA v2.1 (vs. 40,0 °C ZFP taxa fixa) · 100% NaN 2D'
                  : 'NOAA v2.1 Land Bleed (vs. 40.0 °C ZFP fixed-rate) · 100% 2D NaN'}
              </div>
            </div>
            <div>
              <div className="text-3xl font-bold font-mono text-[#c4b5fd] tabular-nums">
                {lang === 'pt' ? '25 / 47,4k' : '25 / 47.4k'}
              </div>
              <div className="text-xs text-zinc-400 mt-1">
                {lang === 'pt'
                  ? 'Arquivos SHA-256 (82,85 MB) · 21/21 gates · 47.393 asserções (0 falhas)'
                  : 'SHA-256 Archives (82.85 MB) · 21/21 gates · 47,393 Assertions (0 fails)'}
              </div>
            </div>
          </div>

          {/* Primary Action Bar */}
          <div className="flex flex-wrap items-center gap-3.5 pt-2">
            <a
              href="#painel"
              className="px-5 py-2.5 bg-[#adff2f] hover:bg-lime-300 text-black text-xs font-mono font-extrabold rounded-lg transition-all flex items-center gap-2 shadow-[0_0_24px_rgba(173,255,47,0.3)] cursor-pointer"
            >
              <Sparkles className="w-4 h-4" />
              <span>{lang === 'pt' ? 'Painel Consolidado & 10 Papers' : 'Consolidated Dashboard & 10 Papers'}</span>
            </a>

            <a
              href={`${import.meta.env.BASE_URL}painel/?lang=${lang}`}
              target="_blank"
              rel="noopener noreferrer"
              className="px-5 py-2.5 bg-zinc-900 hover:bg-zinc-800 text-[#adff2f] text-xs font-mono font-bold rounded-lg border border-[#adff2f]/50 hover:border-[#adff2f] transition-all flex items-center gap-2 cursor-pointer"
            >
              <ExternalLink className="w-4 h-4" />
              <span>{lang === 'pt' ? 'Abrir /painel/ em Tela Cheia' : 'Open /painel/ Full Screen'}</span>
            </a>

            <a
              href={
                lang === 'pt'
                  ? 'https://github.com/byte-od/mixture-of-scars/blob/main/docs/QUICKSTART_CODEC.pt.md'
                  : 'https://github.com/byte-od/mixture-of-scars/blob/main/docs/QUICKSTART_CODEC.md'
              }
              target="_blank"
              rel="noopener noreferrer"
              className="px-5 py-2.5 bg-zinc-900 hover:bg-zinc-800 text-amber-300 text-xs font-mono font-bold rounded-lg border border-amber-300/50 hover:border-amber-300 transition-all flex items-center gap-2 cursor-pointer"
            >
              <Terminal className="w-4 h-4" />
              <span>{lang === 'pt' ? 'Testar em 60s (Guia Rápido v7.2.1)' : 'Try in 60s (Quickstart v7.2.1)'}</span>
            </a>

            <a
              href="https://doi.org/10.5281/zenodo.25334547"
              target="_blank"
              rel="noopener noreferrer"
              className="px-5 py-2.5 bg-zinc-900 hover:bg-zinc-800 text-violet-400 text-xs font-mono font-bold rounded-lg border border-violet-400/40 hover:border-violet-400 transition-all flex items-center gap-2 cursor-pointer"
            >
              <FileText className="w-4 h-4" />
              <span>Paper 0 · Zenodo DOI</span>
            </a>

            <a
              href="https://doi.org/10.5281/zenodo.25308166"
              target="_blank"
              rel="noopener noreferrer"
              className="px-5 py-2.5 bg-zinc-900 hover:bg-zinc-800 text-emerald-400 text-xs font-mono font-bold rounded-lg border border-emerald-400/40 hover:border-emerald-400 transition-all flex items-center gap-2 cursor-pointer"
            >
              <FileText className="w-4 h-4" />
              <span>Paper 0.1 · Zenodo DOI</span>
            </a>

            <a
              href="https://doi.org/10.5281/zenodo.25297999"
              target="_blank"
              rel="noopener noreferrer"
              className="px-5 py-2.5 bg-zinc-900 hover:bg-zinc-800 text-[#38bdf8] text-xs font-mono font-bold rounded-lg border border-[#38bdf8]/40 hover:border-[#38bdf8] transition-all flex items-center gap-2 cursor-pointer"
            >
              <FileText className="w-4 h-4" />
              <span>Paper 1 · Zenodo DOI</span>
            </a>

            <a
              href="#physical-scar-lab"
              className="px-4 py-2.5 bg-zinc-900 hover:bg-zinc-800 text-zinc-200 hover:text-white text-xs font-mono rounded-lg border border-zinc-800 hover:border-[#38bdf8]/60 transition-all flex items-center gap-2 cursor-pointer"
            >
              <Radio className="w-4 h-4 text-[#38bdf8]" />
              <span>{lang === 'pt' ? 'Laboratório Físico' : 'Physical Lab'}</span>
            </a>

            <button
              type="button"
              onClick={() => {
                setAgentModalInitialTab('llmstxt');
                setIsAgentModalOpen(true);
              }}
              className="px-4 py-2.5 bg-zinc-900 hover:bg-zinc-800 text-zinc-200 hover:text-white text-xs font-mono rounded-lg border border-zinc-800 hover:border-zinc-700 transition-all flex items-center gap-2 cursor-pointer"
            >
              <Blocks className="w-4 h-4 text-[#adff2f]" />
              <span>llms.txt &amp; MCP</span>
            </button>

            <a
              href="https://github.com/byte-od/mixture-of-scars"
              target="_blank"
              rel="noopener noreferrer"
              className="p-2.5 bg-zinc-900 hover:bg-zinc-800 text-zinc-400 hover:text-white rounded-lg border border-zinc-800 transition-colors"
              title="GitHub · byte-od/mixture-of-scars"
            >
              <Github className="w-4 h-4" />
            </a>

            <a
              href="mailto:reisfilho1116@gmail.com"
              className="p-2.5 bg-zinc-900 hover:bg-zinc-800 text-zinc-400 hover:text-[#adff2f] rounded-lg border border-zinc-800 transition-colors"
              title="reisfilho1116@gmail.com"
            >
              <Mail className="w-4 h-4" />
            </a>
          </div>

          {/* Flagship Paper 1 Published & Scar-Cache v7.2.1 Card */}
          <div className="relative mt-10 p-6 sm:p-8 rounded-2xl bg-gradient-to-br from-zinc-900/95 via-zinc-950 to-black border-2 border-[#adff2f]/70 shadow-[0_0_40px_rgba(173,255,47,0.14)] overflow-hidden">
            <div className="absolute top-0 right-0 -mr-20 -mt-20 w-72 h-72 bg-[#adff2f]/10 rounded-full blur-3xl pointer-events-none" />

            <div className="relative z-10 flex flex-col lg:flex-row items-start lg:items-center justify-between gap-6">
              <div className="space-y-3 max-w-3xl">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-lg leading-snug text-[11px] font-mono font-bold bg-[#adff2f]/15 text-[#adff2f] border border-[#adff2f]/40 shadow-xs">
                    <Sparkles className="w-3.5 h-3.5 animate-pulse" />
                    {lang === 'pt'
                      ? 'RELEASE v7.2.1 · PAPER 1 PUBLICADO (ZENODO v4.0.0) · CI VERDE macOS + LINUX'
                      : 'RELEASE v7.2.1 · PAPER 1 PUBLISHED (ZENODO v4.0.0) · macOS + LINUX CI GREEN'}
                  </span>
                  <a
                    href="https://doi.org/10.5281/zenodo.25297999"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 text-[11px] font-mono text-[#38bdf8] hover:underline bg-zinc-900 px-2.5 py-1 rounded border border-zinc-800"
                  >
                    <FileText className="w-3 h-3" />
                    <span>DOI 10.5281/zenodo.25297999</span>
                  </a>
                  <a
                    href="https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 text-[11px] font-mono text-amber-300 hover:underline bg-zinc-900 px-2.5 py-1 rounded border border-zinc-800"
                  >
                    <Terminal className="w-3 h-3" />
                    <span>scar-cli bench-file (.fits/.nc/.npy) · pkg-config</span>
                  </a>
                </div>

                <h2 className="text-2xl sm:text-3xl font-black text-white tracking-tight leading-tight">
                  {lang === 'pt'
                    ? 'Compressão Científica Nativa (C11/Metal/CUDA) em 25 Arquivos Públicos de Física (JWST, eROSITA, NOAA, Noto, LIGO)'
                    : 'Self-Contained Scientific Array Compression (C11/Metal/CUDA) Across 25 Public Physical Archives (JWST, eROSITA, NOAA, Noto, LIGO)'}
                </h2>

                <p className="text-xs sm:text-sm text-zinc-300 leading-relaxed">
                  {lang === 'pt'
                    ? 'Menor RMSE que ZFP 1.0.1 (taxa fixa, O(1)) em 8/8 arquivos modernos (1,40×–4,33×) e 7/8 clássicos, 54,6× menos erro de pico no NASA JWST MIRI 2D e 82,1× menos no SRG/eROSITA DR1 (157,2× em E8), 100% dos NaNs preservados em 4/4 FITS 2D onde o SPERR 0.8.5 aborta com SIGABRT em 5/5 arquivos, pré-condicionamento Behrens–Scharf no LIGO e SCache O(1) com apagamento 0x00 em 49 µs — com seção dedicada de Escopo e Limitações mostrando onde SZ3, SPERR e ZFP em precisão fixa vencem.'
                    : 'Lower RMSE than ZFP 1.0.1 fixed-rate (O(1)) on 8/8 Modern v3 (1.40×–4.33×) and 7/8 Classic v2 archives, 54.6× lower PSF peak error on NASA JWST MIRI 2D and 82.1× lower on SRG/eROSITA DR1 (157.2× in E8), 100% raw 2D FITS NaN preservation on 4/4 files where SPERR 0.8.5 aborts with SIGABRT on 5/5 raw-NaN archives, Behrens–Scharf LIGO conditioning, and O(1) SCache with 49 µs RAM 0x00 erasure — paired with an explicit Scope & Limitations section detailing where SZ3, SPERR, and ZFP fixed-accuracy remain superior.'}
                </p>

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2">
                  <div className="p-2.5 rounded-lg bg-zinc-900/80 border border-zinc-800">
                    <span className="text-[10px] font-mono text-zinc-500 block">
                      {lang === 'pt' ? 'Pico JWST / eROSITA (vs. ZFP taxa fixa)' : 'JWST / eROSITA Peak (vs. ZFP fixed-rate)'}
                    </span>
                    <span className="text-xs sm:text-sm font-mono font-bold text-[#adff2f]">
                      {lang === 'pt' ? '54,6× / 82,1× menor' : '54.6× / 82.1× lower'}
                    </span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-zinc-900/80 border border-zinc-800">
                    <span className="text-[10px] font-mono text-zinc-500 block">
                      {lang === 'pt' ? 'NaN FITS 2D Bruto' : 'Raw 2D FITS NaN'}
                    </span>
                    <span className="text-xs sm:text-sm font-mono font-bold text-[#38bdf8]">100% (SPERR SIGABRT)</span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-zinc-900/80 border border-zinc-800">
                    <span className="text-[10px] font-mono text-zinc-500 block">
                      {lang === 'pt' ? 'Limpeza RAM .uscar v2' : '.uscar v2 RAM Wipe'}
                    </span>
                    <span className="text-xs sm:text-sm font-mono font-bold text-emerald-400">
                      {lang === 'pt' ? '49,0 µs · Δbytes=0' : '49.0 µs · Δbytes=0'}
                    </span>
                  </div>
                  <div className="p-2.5 rounded-lg bg-zinc-900/80 border border-zinc-800">
                    <span className="text-[10px] font-mono text-zinc-500 block">
                      {lang === 'pt' ? 'Apple M2 Metal ZC (2D E8)' : 'Apple M2 Metal ZC (2D E8)'}
                    </span>
                    <span className="text-xs sm:text-sm font-mono font-bold text-[#c4b5fd]">
                      {lang === 'pt' ? '521 MB/s Cod. · 5,25 GB/s Dec.' : '521 MB/s Enc · 5.25 GB/s Dec'}
                    </span>
                  </div>
                </div>
              </div>

              <div className="flex flex-col sm:flex-row lg:flex-col gap-3 w-full lg:w-auto shrink-0">
                <a
                  href="https://doi.org/10.5281/zenodo.25297999"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="px-5 py-3 rounded-xl bg-[#adff2f] hover:bg-lime-300 text-black font-mono text-xs font-bold transition-all flex items-center justify-center gap-2 shadow-lg shadow-lime-400/20 cursor-pointer"
                >
                  <FileText className="w-4 h-4" />
                  <span>{lang === 'pt' ? 'Ler Paper 1 no Zenodo' : 'Read Paper 1 on Zenodo'}</span>
                </a>

                <a
                  href={
                    lang === 'pt'
                      ? 'https://github.com/byte-od/mixture-of-scars/blob/main/docs/QUICKSTART_CODEC.pt.md'
                      : 'https://github.com/byte-od/mixture-of-scars/blob/main/docs/QUICKSTART_CODEC.md'
                  }
                  target="_blank"
                  rel="noopener noreferrer"
                  className="px-5 py-2.5 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-amber-300 font-mono text-xs font-bold border border-amber-300/40 transition-all flex items-center justify-center gap-2 cursor-pointer"
                >
                  <Terminal className="w-3.5 h-3.5" />
                  <span>{lang === 'pt' ? 'Testar nos Seus Dados (60s)' : 'Test on Your Data (60s)'}</span>
                </a>

                <a
                  href="https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="px-5 py-2.5 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-[#38bdf8] font-mono text-xs font-bold border border-[#38bdf8]/40 transition-all flex items-center justify-center gap-2 cursor-pointer"
                >
                  <Github className="w-3.5 h-3.5" />
                  <span>{lang === 'pt' ? 'Release v7.2.1 & Código' : 'Release v7.2.1 & Code'}</span>
                </a>

                <a
                  href={`${import.meta.env.BASE_URL}painel/?lang=${lang}`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="px-5 py-2.5 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white font-mono text-xs border border-zinc-800 transition-all flex items-center justify-center gap-2 cursor-pointer"
                >
                  <PlayCircle className="w-3.5 h-3.5 text-[#adff2f]" />
                  <span>{lang === 'pt' ? 'Painel Completo (/painel/)' : 'Full Dashboard (/painel/)'}</span>
                </a>

                <a
                  href="https://github.com/byte-od/mixture-of-scars/blob/main/paper_latex/PAPER_ROADMAP.md"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="px-5 py-2 rounded-xl bg-zinc-950 hover:bg-zinc-900 text-zinc-400 hover:text-white font-mono text-[11px] border border-zinc-800 transition-all flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <span>{lang === 'pt' ? 'Roadmap dos 10 Papers (A–D)' : '10-Paper Roadmap (A–D)'}</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
              </div>
            </div>
          </div>
        </section>

        {/* CHAPTER 01: CONSOLIDATED SCAR-CACHE DASHBOARD (25 BENCHMARKS, 10 PAPERS & 4 FRONTIERS) */}
        <UnifiedResearchDashboard lang={lang} />

        {/* CHAPTER 02: DOMAIN-INDEPENDENT PHYSICAL SCAR LAB (Browser Workbench) */}
        <PhysicalScarLab lang={lang} />

        {/* CHAPTER 03: ORIGIN STORY OF THE SCAR OPERATOR — AURA / SYSTEM ONE */}
        <section id="aura-origin" className="space-y-6 scroll-mt-24">
          <div className="space-y-2 border-b border-zinc-800 pb-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-mono text-[#c4b5fd] uppercase tracking-wider">
                {lang === 'pt'
                  ? '03. História & Origem · Onde Nasceu o Operador Cicatriz (34,8 KB O(1))'
                  : '03. Origin Story · Where the Scar Operator Was Born (34.8 KB O(1))'}
              </span>
              <a
                href="https://github.com/byte-od/system_one"
                target="_blank"
                rel="noopener noreferrer"
                className="text-xs font-mono text-zinc-400 hover:text-white inline-flex items-center gap-1.5"
              >
                <Github className="w-3.5 h-3.5" />
                <span>github.com/byte-od/system_one</span>
                <ExternalLink className="w-3.5 h-3.5" />
              </a>
            </div>
            <h2 className="text-3xl sm:text-4xl font-black text-white tracking-tight">
              {lang === 'pt'
                ? 'O Nascimento do Operador Cicatriz (AURA / System One)'
                : 'The Birth of the Scar Operator (AURA / System One)'}
            </h2>
          </div>

          <div className="p-6 sm:p-8 rounded-3xl bg-zinc-950/85 border border-zinc-800 space-y-5">
            <p className="text-sm sm:text-base text-zinc-200 leading-relaxed">
              {lang === 'pt'
                ? 'A matemática de cicatrizes não começou tentando comprimir modelos de linguagem prontos. Ela nasceu no projeto AURA / System One, ao investigar uma pergunta simples: por que sistemas de IA acumulam gigabytes de histórico repetitivo e ainda assim esquecem o único evento raro que realmente importava? Na biologia e na física, um sistema eficiente não grava cada segundo da própria rotina — ele mantém sua estrutura leve e registra apenas "cicatrizes" permanentes onde sofreu um choque real de surpresa.'
                : 'Scar mathematics did not begin as an attempt to compress off-the-shelf language models. It was born inside AURA / System One while investigating a fundamental question: why do AI systems accumulate gigabytes of repetitive history yet still forget the single rare shock that actually mattered? Physical and biological systems do not record every routine second — they keep a lightweight substrate and etch permanent "scars" only where an unexpected prediction shock strikes.'}
            </p>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
              <div className="p-4 rounded-2xl bg-zinc-900/70 border border-zinc-800 space-y-1.5">
                <div className="font-mono font-bold text-[#c4b5fd] uppercase">
                  {lang === 'pt'
                    ? '1. GradientScarMemory (34,8 KB) → SCache O(1)'
                    : '1. GradientScarMemory (34.8 KB) → O(1) SCache'}
                </div>
                <p className="text-zinc-400 leading-relaxed">
                  {lang === 'pt'
                    ? 'Substituí históricos episódicos que cresciam sem fim por uma matriz associativa fixa de 34.816 bytes modulada pelo choque de surpresa temporal (Surpresa = R_0 − V(s_0)), ignorando estados triviais. É exatamente esse operador que hoje substitui o KV Cache linear O(T) em LLMs de 72,7B, no ScarNativeLM v6.0 e nas caixas-pretas espaciais do ScarCodec.'
                    : 'I replaced unbounded episodic buffers with a fixed 34,816-byte associative matrix gated by temporal prediction surprise (Surprise = R_0 − V(s_0)), filtering out routine states. That exact operator evolved into O(1) SCache across 72.7B LLMs, ScarNativeLM v6.0, and ScarCodec spacecraft black-boxes.'}
                </p>
              </div>

              <div className="p-4 rounded-2xl bg-zinc-900/70 border border-zinc-800 space-y-1.5">
                <div className="font-mono font-bold text-[#adff2f] uppercase">
                  {lang === 'pt'
                    ? '2. Batedores Ghost-Jump → Desacoplamento'
                    : '2. Ghost-Jump Scouts → Decoupled Inference'}
                </div>
                <p className="text-zinc-400 leading-relaxed">
                  {lang === 'pt'
                    ? 'Para explorar bifurcações de alta incerteza sem poluir o núcleo reflexivo (~0,23 ms em CPU), criei Batedores de Fronteira isolados que sondam passos à frente e gravam cicatrizes de choque — originando tanto a decodificação especulativa sem perdas (Ghost-Jump KL = 0,0000) quanto os cartuchos externos Zero-SGD.'
                    : 'To probe high-uncertainty bifurcations ahead in time without polluting the fast reflexive core (~0.23 ms CPU), I built isolated Frontier Ghost-Jump Scouts — directly inspiring both lossless Ghost-Jump speculative decoding (KL = 0.0000) and detached Zero-SGD knowledge cartridges.'}
                </p>
              </div>

              <div className="p-4 rounded-2xl bg-zinc-900/70 border border-zinc-800 space-y-1.5">
                <div className="font-mono font-bold text-[#38bdf8] uppercase">
                  {lang === 'pt'
                    ? '3. Tri-Compass → Projetores P_⊥ & MoS'
                    : '3. Tri-Compass → P_⊥ Projectors & MoS'}
                </div>
                <p className="text-zinc-400 leading-relaxed">
                  {lang === 'pt'
                    ? 'A ideia de separar a estrutura invariante do ruído superficial (subtraindo o centro temático antes de ler a assinatura latente) evoluiu para os projetores de subespaço ortogonal P_⊥ — hoje responsáveis por alinhar PT/EN/ES/FR sem retrabalho, cancelar interferência em telescópios e guiar nuvens 3D no PointScarFlow.'
                    : 'Separating invariant structure from surface nuisance (centering cluster means to isolate latent signatures) evolved directly into orthogonal subspace projectors P_⊥ — now powering PT/EN/ES/FR cross-lingual routing, telescope interference nulling, and 3D PointScarFlow conditioning.'}
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* CHAPTER 04: SCAR ARCHITECTURE MODULES & PUBLICATIONS */}
        <section id="scar-ecosystem" className="space-y-6 scroll-mt-24">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between border-b border-zinc-800 pb-4 gap-3">
            <div>
              <span className="text-xs font-mono text-[#adff2f] uppercase tracking-wider">
                {lang === 'pt'
                  ? '04. Pilares da Arquitetura de Cicatrizes & Código Aberto'
                  : '04. Scar Architecture Pillars & Open-Source Releases'}
              </span>
              <h2 className="text-3xl sm:text-4xl font-black text-white tracking-tight mt-1">
                {lang === 'pt'
                  ? 'Motores, Codecs & Publicações Científicas'
                  : 'Engines, Codecs & Scientific Publications'}
              </h2>
            </div>
            <a
              href="https://github.com/byte-od/mixture-of-scars"
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs font-mono text-zinc-400 hover:text-white flex items-center gap-1"
            >
              <span>github.com/byte-od/mixture-of-scars</span>
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
          </div>

          <ProjectShowcase lang={lang} />
        </section>

        {/* CHAPTER 05: TECHNICAL DOSSIER & FAQ */}
        <FaqSection lang={lang} />

        {/* CHAPTER 06: AUTHOR IDENTITY & DIRECT CONTACT */}
        <section id="contact" className="p-8 sm:p-12 bg-zinc-950/80 border border-zinc-800 rounded-3xl relative overflow-hidden scroll-mt-24">
          <div className="relative z-10 max-w-4xl space-y-6">
            <span className="text-xs font-mono text-[#adff2f] uppercase tracking-wider">
              {lang === 'pt' ? '06. AUTORIA & CONTATO DIRETO' : '06. AUTHORSHIP & DIRECT CONTACT'}
            </span>
            <h2 className="text-2xl sm:text-4xl font-black text-white tracking-tight leading-tight">
              Julio Cesar da Costa Reis Filho
            </h2>
            <p className="text-sm sm:text-base text-zinc-300 leading-relaxed">
              {lang === 'pt'
                ? 'Pesquisador independente (Byte-OD) e criador da arquitetura nativa ScarCodec v7.2.1 (C11/SIMD, Apple Metal Zero-Copy, NVIDIA CUDA), SCache Associativo O(1) (Δbytes = 0), Mixture of Scars (MoS, 100% Pós-Transformer Noble-8 QMC), PointScarFlow 3D e AURA / System One. Paper 0 (DOI 10.5281/zenodo.25334547), Paper 0.1 (DOI 10.5281/zenodo.25308166), Paper 1 (DOI 10.5281/zenodo.25297999) e Arquivo de Software v7.2.0 (DOI 10.5281/zenodo.25393860) publicados no Zenodo (ORCID 0009-0002-0030-5296). Aberto a testes em dados reais de observatórios, clima, sismologia, telemetria, raio-X/TC, HPC e colaborações de P&D.'
                : 'Independent researcher (Byte-OD) and creator of native ScarCodec v7.2.1 (C11/SIMD, Apple Metal Zero-Copy, NVIDIA CUDA), constant-memory O(1) SCache (Δbytes = 0), Mixture of Scars (MoS, 100% Post-Transformer Noble-8 QMC), PointScarFlow 3D, and AURA / System One. Paper 0 (DOI 10.5281/zenodo.25334547), Paper 0.1 (DOI 10.5281/zenodo.25308166), Paper 1 (DOI 10.5281/zenodo.25297999), and Software Archive v7.2.0 (DOI 10.5281/zenodo.25393860) published on Zenodo (ORCID 0009-0002-0030-5296). Open to real-world data testing (observatories, climate, seismology, telemetry, X-ray/CT, HPC) and R&D collaborations.'}
            </p>

            <div className="p-4 rounded-xl bg-zinc-900/70 border border-zinc-800/90 text-xs sm:text-sm text-zinc-300 leading-relaxed">
              <span className="font-mono font-bold text-[#adff2f] uppercase tracking-wider mr-2">
                {lang === 'pt' ? 'Modelo Open-Core & Licenciamento Comercial:' : 'Open-Core & Commercial Licensing:'}
              </span>
              {lang === 'pt'
                ? 'Núcleo científico, formatos abertos e plugins Zarr v3 / HDF5 / LibPressio são distribuídos sob Apache-2.0. Conectores industriais e regulados (energia IEC 61850/OPC-UA, óleo & gás SEG-Y, saúde DICOM, S3 Range distribuído), segurança comportamental em produção (eBPF/WAF/MCP), ports embarcados RTOS/FPGA, modelos treinados em escala e pacotes SLA estão disponíveis sob licenciamento comercial via Byte-OD.'
                : 'The core scientific library, open container specs, and Zarr v3 / HDF5 / LibPressio plugins are released under Apache-2.0. Industrial and regulated connectors (IEC 61850/OPC-UA energy, SEG-Y seismic, DICOM, distributed cloud HTTP-Range), production behavioral security daemons (eBPF/WAF/MCP), embedded RTOS/FPGA ports, large-scale trained models, and SLA/compliance packages are available under commercial licensing via Byte-OD.'}
            </div>

            <ContactPromptConsole
              lang={lang}
              onOpenTerminal={() => setIsTerminalOpen(true)}
            />

            <div className="flex flex-wrap items-center gap-4 pt-4 border-t border-zinc-800/80">
              <button
                type="button"
                onClick={() => setIsTerminalOpen(true)}
                className="px-6 py-3 bg-[#adff2f] text-black font-mono text-xs font-bold rounded-xl hover:bg-lime-300 transition-all flex items-center gap-2 cursor-pointer shadow-lg shadow-lime-400/10"
              >
                <Terminal className="w-4 h-4" />
                <span>{lang === 'pt' ? 'Abrir Scar Kernel CLI' : 'Launch Scar Kernel CLI'}</span>
              </button>

              <a
                href="mailto:reisfilho1116@gmail.com"
                className="px-6 py-3 bg-zinc-900 hover:bg-zinc-800 text-white font-mono text-xs rounded-xl border border-zinc-800 hover:border-zinc-700 transition-all flex items-center gap-2"
              >
                <Mail className="w-4 h-4 text-[#38bdf8]" />
                <span>reisfilho1116@gmail.com</span>
              </a>

              <a
                href="https://github.com/byte-od/mixture-of-scars"
                target="_blank"
                rel="noopener noreferrer"
                className="px-6 py-3 bg-zinc-900 hover:bg-zinc-800 text-zinc-200 hover:text-white font-mono text-xs rounded-xl border border-zinc-800 hover:border-zinc-700 transition-all flex items-center gap-2"
              >
                <Github className="w-4 h-4 text-[#adff2f]" />
                <span>byte-od/mixture-of-scars</span>
              </a>

              <a
                href="https://linkedin.com/in/juliocrfilho"
                target="_blank"
                rel="noopener noreferrer"
                className="px-6 py-3 bg-zinc-900 hover:bg-zinc-800 text-zinc-200 hover:text-white font-mono text-xs rounded-xl border border-zinc-800 hover:border-[#0a66c2]/50 transition-all flex items-center gap-2 group"
              >
                <Linkedin className="w-4 h-4 text-[#0a66c2] group-hover:text-[#38bdf8] transition-colors" />
                <span>LinkedIn /in/juliocrfilho</span>
              </a>
            </div>
          </div>
        </section>
      </main>

      {/* FOOTER */}
      <footer className="border-t border-zinc-900/80 py-8 px-6 lg:px-12 text-zinc-500 font-mono text-xs relative z-10">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-2 flex-wrap">
            <span>© 2026 Julio Cesar da Costa Reis Filho</span>
            <span aria-hidden="true">·</span>
            <span className="text-zinc-400">Mixture of Scars (MoS) &amp; SCache O(1)</span>
          </div>
          <div className="flex items-center gap-4 flex-wrap">
            <button
              type="button"
              onClick={() => setIsAgentModalOpen(true)}
              aria-haspopup="dialog"
              className="text-[#adff2f] hover:text-white transition-colors cursor-pointer flex items-center gap-1.5 font-semibold"
            >
              <Bot className="w-3.5 h-3.5" />
              <span>{lang === 'pt' ? 'Dossiê IA (llms.txt)' : 'AI Dossier (llms.txt)'}</span>
            </button>
            <a
              href={`${import.meta.env.BASE_URL}painel/?lang=${lang}`}
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[#adff2f] transition-colors"
            >
              {lang === 'pt' ? 'Painel v7.2' : 'Dashboard v7.2'}
            </a>
            <a
              href="https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-amber-300 transition-colors"
            >
              Release v7.2.1
            </a>
            <a
              href={
                lang === 'pt'
                  ? 'https://github.com/byte-od/mixture-of-scars/blob/main/docs/QUICKSTART_CODEC.pt.md'
                  : 'https://github.com/byte-od/mixture-of-scars/blob/main/docs/QUICKSTART_CODEC.md'
              }
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[#38bdf8] transition-colors"
            >
              {lang === 'pt' ? 'Guia 60s' : '60s Quickstart'}
            </a>
            <a
              href="https://doi.org/10.5281/zenodo.25393860"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-white transition-colors"
            >
              {lang === 'pt' ? 'DOI de Software (v7.2.0)' : 'Software DOI (v7.2.0)'}
            </a>
            <a
              href="https://doi.org/10.5281/zenodo.25334547"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-violet-400 transition-colors"
            >
              Paper 0 DOI
            </a>
            <a
              href="https://doi.org/10.5281/zenodo.25308166"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-emerald-400 transition-colors"
            >
              Paper 0.1 DOI
            </a>
            <a
              href="https://doi.org/10.5281/zenodo.25297999"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[#38bdf8] transition-colors"
            >
              Paper 1 DOI
            </a>
            <a
              href="https://orcid.org/0009-0002-0030-5296"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-white transition-colors"
            >
              ORCID
            </a>
            <a
              href="https://github.com/byte-od/mixture-of-scars"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[#adff2f] transition-colors"
            >
              GitHub
            </a>
            <a
              href="https://linkedin.com/in/juliocrfilho"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[#38bdf8] transition-colors flex items-center gap-1"
            >
              <Linkedin className="w-3.5 h-3.5 text-[#0a66c2]" />
              <span>LinkedIn</span>
            </a>
            <a href="mailto:reisfilho1116@gmail.com" className="hover:text-[#adff2f] transition-colors">
              {lang === 'pt' ? 'E-mail' : 'Email'}
            </a>
            <button
              type="button"
              onClick={() => setIsTerminalOpen(true)}
              className="hover:text-white transition-colors cursor-pointer"
            >
              Scar CLI
            </button>
          </div>
        </div>
      </footer>

      {/* Scar Kernel Terminal Modal */}
      <TerminalModal
        isOpen={isTerminalOpen}
        onClose={() => setIsTerminalOpen(false)}
        lang={lang}
      />

      {/* Structured AI Agent & LLMs.txt Modal */}
      <AgentViewModal
        isOpen={isAgentModalOpen}
        onClose={() => setIsAgentModalOpen(false)}
        lang={lang}
        initialTab={agentModalInitialTab}
      />

      {/* Sovereign JARVIS + PointScarFlow v1.0 3D Stage (disabled while ScarField v10 Tabula-Rasa matures) */}
      {ENABLE_JARVIS_WIDGET && <PortfolioAgentWidget lang={lang} />}
    </div>
  );
}
