import React, { useEffect, useRef, useState } from 'react';
import {
  BarChart3,
  BookOpen,
  Compass,
  ExternalLink,
  FileText,
  Github,
  Layers,
  Maximize2,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react';

interface UnifiedResearchDashboardProps {
  lang: 'en' | 'pt';
}

type PanelTab = 'consolidado' | 'guia' | 'roadmap' | 'papers';

const VALID_TABS: readonly PanelTab[] = ['consolidado', 'guia', 'roadmap', 'papers'];

export const UnifiedResearchDashboard: React.FC<UnifiedResearchDashboardProps> = ({ lang }) => {
  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const [activeTab, setActiveTab] = useState<PanelTab>('consolidado');
  const [simpleMode, setSimpleMode] = useState<boolean>(false);
  const [iframeHeight, setIframeHeight] = useState<number>(1180);
  const [isLoaded, setIsLoaded] = useState<boolean>(false);

  const panelUrl = `${import.meta.env.BASE_URL}painel/index.html`;
  // Keep initial iframe src stable so switching lang/tab uses postMessage without reloading
  const initialSrcRef = useRef<string>(`${panelUrl}?embed=1&theme=dark&tab=consolidado&lang=${lang}`);
  const fullPageUrl = `${import.meta.env.BASE_URL}painel/`;

  useEffect(() => {
    const handleMessage = (event: MessageEvent) => {
      const iframeWin = iframeRef.current?.contentWindow;
      if (!iframeWin || event.source !== iframeWin) {
        return;
      }
      if (event.origin !== window.location.origin) {
        return;
      }
      const data = event.data;
      if (!data || typeof data !== 'object') return;
      if (data.type === 'scar-panel-height' && typeof data.height === 'number' && Number.isFinite(data.height)) {
        const clamped = Math.max(760, Math.min(26000, Math.ceil(data.height) + 24));
        setIframeHeight(clamped);
      } else if (
        data.type === 'scar-panel-tab-changed' &&
        typeof data.tab === 'string' &&
        (VALID_TABS as readonly string[]).includes(data.tab)
      ) {
        setActiveTab(data.tab as PanelTab);
      }
    };
    window.addEventListener('message', handleMessage);
    return () => window.removeEventListener('message', handleMessage);
  }, []);

  useEffect(() => {
    const win = iframeRef.current?.contentWindow;
    if (win && isLoaded) {
      win.postMessage({ type: 'scar-panel-set-lang', lang }, window.location.origin);
    }
  }, [lang, isLoaded]);

  const switchTab = (tab: PanelTab) => {
    setActiveTab(tab);
    const win = iframeRef.current?.contentWindow;
    if (win) {
      win.postMessage({ type: 'scar-panel-set-tab', tab }, window.location.origin);
    }
  };

  const toggleSimpleMode = () => {
    const next = !simpleMode;
    setSimpleMode(next);
    const win = iframeRef.current?.contentWindow;
    if (win) {
      win.postMessage({ type: 'scar-panel-set-mode', simple: next }, window.location.origin);
    }
  };

  const tabs: Array<{ id: PanelTab; label: string; icon: React.ComponentType<{ className?: string }> }> = [
    {
      id: 'consolidado',
      label: lang === 'pt' ? '1. Benchmarks (25 Arquivos)' : '1. Benchmarks (25 Archives)',
      icon: BarChart3,
    },
    {
      id: 'guia',
      label: lang === 'pt' ? '2. Resumo Rápido' : '2. Plain-Language Guide',
      icon: BookOpen,
    },
    {
      id: 'roadmap',
      label: lang === 'pt' ? '3. Roadmap Completo & Limites' : '3. Full Roadmap & Limits',
      icon: Compass,
    },
    {
      id: 'papers',
      label: lang === 'pt' ? '4. Série de 10 Papers & Figuras' : '4. 10-Paper Series & Figures',
      icon: Layers,
    },
  ];

  return (
    <section id="painel" className="space-y-6 scroll-mt-24">
      {/* Section Header */}
      <div className="space-y-2 border-b border-zinc-800 pb-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs font-mono text-[#adff2f] uppercase tracking-wider flex items-center gap-2">
            <ShieldCheck className="w-3.5 h-3.5" />
            <span>
              {lang === 'pt'
                ? '01. Painel Consolidado Scar-Cache · v7.2.1 · Papers 0, 0.1 & 1 Publicados no Zenodo'
                : '01. Consolidated Scar-Cache Dashboard · v7.2.1 · Papers 0, 0.1 & 1 Published on Zenodo'}
            </span>
          </span>
          <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
            <a
              href="https://doi.org/10.5281/zenodo.25334547"
              target="_blank"
              rel="noopener noreferrer"
              className="text-violet-400 hover:underline inline-flex items-center gap-1"
            >
              <FileText className="w-3.5 h-3.5" />
              <span>Paper 0 · 10.5281/zenodo.25334547</span>
            </a>
            <a
              href="https://doi.org/10.5281/zenodo.25308166"
              target="_blank"
              rel="noopener noreferrer"
              className="text-emerald-400 hover:underline inline-flex items-center gap-1"
            >
              <FileText className="w-3.5 h-3.5" />
              <span>Paper 0.1 · 10.5281/zenodo.25308166</span>
            </a>
            <a
              href="https://doi.org/10.5281/zenodo.25297999"
              target="_blank"
              rel="noopener noreferrer"
              className="text-[#38bdf8] hover:underline inline-flex items-center gap-1"
            >
              <FileText className="w-3.5 h-3.5" />
              <span>Paper 1 · 10.5281/zenodo.25297999</span>
            </a>
            <a
              href="https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1"
              target="_blank"
              rel="noopener noreferrer"
              className="text-amber-300 hover:underline inline-flex items-center gap-1"
            >
              <Github className="w-3.5 h-3.5" />
              <span>Release v7.2.1</span>
            </a>
            <a
              href="https://github.com/byte-od/mixture-of-scars/tree/eb455b7"
              target="_blank"
              rel="noopener noreferrer"
              className="text-zinc-400 hover:text-white inline-flex items-center gap-1"
            >
              <Github className="w-3.5 h-3.5" />
              <span>Paper 1 · eb455b7</span>
            </a>
            <a
              href={`${fullPageUrl}?tab=${activeTab}&lang=${lang}`}
              target="_blank"
              rel="noopener noreferrer"
              className="px-3 py-1 rounded-lg bg-[#adff2f]/15 text-[#adff2f] border border-[#adff2f]/40 hover:bg-[#adff2f]/25 transition-colors inline-flex items-center gap-1.5 font-semibold"
            >
              <Maximize2 className="w-3.5 h-3.5" />
              <span>{lang === 'pt' ? 'Abrir Tela Cheia (/painel/)' : 'Open Full Screen (/painel/)'}</span>
              <ExternalLink className="w-3 h-3" />
            </a>
          </div>
        </div>

        <h2 className="text-3xl sm:text-4xl font-black text-white tracking-tight">
          {lang === 'pt'
            ? 'Benchmarks Reais (25 Arquivos), Série de 10 Papers & 4 Fronteiras (A–D)'
            : 'Real Benchmarks (25 Archives), 10-Paper Series & 4 Frontiers (A–D)'}
        </h2>
        <p className="text-sm text-zinc-400 max-w-4xl">
          {lang === 'pt'
            ? 'Painel interativo completo sincronizado diretamente com o repositório nativo C11/Metal/CUDA (zero dependências externas): comparações diretas contra ZFP 1.0.1, SZ3 3.4.0, SPERR 0.8.5 e C-Blosc2 3.6.1, limites honestos, figuras vetoriais do Paper 1 e roadmap completo até o Horizonte H3.'
            : 'Complete interactive dashboard synced directly with the native C11/Metal/CUDA repository (zero third-party dependencies): head-to-head benchmarks against ZFP 1.0.1, SZ3 3.4.0, SPERR 0.8.5, and C-Blosc2 3.6.1, explicit limitations, Paper 1 figures, and the complete roadmap through Horizon H3.'}
        </p>
      </div>

      {/* Unified Tab Bar (sole navigation bar in embed mode — inner duplicate chrome hidden) */}
      <div className="flex flex-wrap items-center justify-between gap-3 p-3 rounded-2xl bg-zinc-950/90 border border-zinc-800">
        <div
          role="tablist"
          aria-label={lang === 'pt' ? 'Abas do painel consolidado' : 'Consolidated dashboard tabs'}
          className="flex flex-wrap items-center gap-2"
        >
          {tabs.map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => switchTab(t.id)}
                className={`px-3.5 py-2 rounded-xl text-xs font-mono font-semibold transition-all inline-flex items-center gap-1.5 cursor-pointer border ${
                  active
                    ? 'bg-[#adff2f] text-black border-[#adff2f] shadow-sm shadow-lime-400/20'
                    : 'bg-zinc-900 text-zinc-300 border-zinc-800 hover:border-zinc-700 hover:text-white'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{t.label}</span>
              </button>
            );
          })}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {(activeTab === 'consolidado' || activeTab === 'roadmap') && (
            <button
              type="button"
              aria-pressed={simpleMode}
              onClick={toggleSimpleMode}
              className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition-colors inline-flex items-center gap-1.5 cursor-pointer ${
                simpleMode
                  ? 'bg-[#38bdf8]/15 text-[#38bdf8] border-[#38bdf8]/50 font-semibold'
                  : 'bg-zinc-900 text-zinc-300 border-zinc-800 hover:border-zinc-700 hover:text-white'
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span>
                {lang === 'pt'
                  ? simpleMode
                    ? 'Modo: Resumo Leigo'
                    : 'Modo: Completo'
                  : simpleMode
                  ? 'Mode: Plain Summary'
                  : 'Mode: Full Technical'}
              </span>
            </button>
          )}
          <a
            href={`${fullPageUrl}?tab=${activeTab}&lang=${lang}`}
            target="_blank"
            rel="noopener noreferrer"
            className="text-xs font-mono text-zinc-400 hover:text-[#adff2f] inline-flex items-center gap-1.5 px-2.5 py-1.5"
          >
            <span>{lang === 'pt' ? 'Link direto desta aba' : 'Direct link to this tab'}</span>
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      </div>

      {/* Embedded Isolated Dashboard Container */}
      <div className="relative rounded-2xl border border-zinc-800 bg-[#07080a] overflow-hidden shadow-2xl shadow-black/50">
        {!isLoaded && (
          <div className="px-6 py-10 text-center font-mono text-xs text-zinc-400">
            {lang === 'pt'
              ? 'Carregando painel consolidado Scar-Cache v7.2.1...'
              : 'Loading consolidated Scar-Cache v7.2.1 dashboard...'}
          </div>
        )}
        <iframe
          ref={iframeRef}
          src={initialSrcRef.current}
          title={
            lang === 'pt'
              ? 'Painel Consolidado ScarCodec & Mixture of Scars v7.2.1'
              : 'Consolidated ScarCodec & Mixture of Scars v7.2.1 Dashboard'
          }
          onLoad={() => {
            setIsLoaded(true);
            const win = iframeRef.current?.contentWindow;
            if (win) {
              win.postMessage({ type: 'scar-panel-set-lang', lang }, window.location.origin);
              if (activeTab !== 'consolidado') {
                win.postMessage({ type: 'scar-panel-set-tab', tab: activeTab }, window.location.origin);
              }
              if (simpleMode) {
                win.postMessage({ type: 'scar-panel-set-mode', simple: true }, window.location.origin);
              }
            }
          }}
          style={{ height: `${iframeHeight}px` }}
          className="w-full border-0 block bg-[#07080a] transition-[height] duration-200"
        />
      </div>
    </section>
  );
};
