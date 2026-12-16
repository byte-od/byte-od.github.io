import React, { useState, useRef, useEffect } from 'react';
import {
  Terminal,
  Globe,
  Bot,
  Menu,
  ChevronRight,
  Cpu,
  Radio,
  GitBranch,
  Send,
  Compass,
  Sparkles,
  FlaskConical,
  Brain,
  Zap,
  HelpCircle,
} from 'lucide-react';

interface NavbarProps {
  lang: 'en' | 'pt';
  setLang: (lang: 'en' | 'pt') => void;
  onOpenTerminal: () => void;
  onOpenAgentView: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({
  lang,
  setLang,
  onOpenTerminal,
  onOpenAgentView,
}) => {
  const [isMenuOpen, setIsMenuOpen] = useState(false);
  const closeTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const menuContainerRef = useRef<HTMLDivElement | null>(null);

  const handleMouseEnter = () => {
    if (closeTimeoutRef.current) {
      clearTimeout(closeTimeoutRef.current);
      closeTimeoutRef.current = null;
    }
    setIsMenuOpen(true);
  };

  const handleMouseLeave = () => {
    closeTimeoutRef.current = setTimeout(() => {
      setIsMenuOpen(false);
    }, 200);
  };

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setIsMenuOpen(false);
      }
    };
    const handlePointerDown = (e: MouseEvent | TouchEvent) => {
      if (menuContainerRef.current && !menuContainerRef.current.contains(e.target as Node)) {
        setIsMenuOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('touchstart', handlePointerDown);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('touchstart', handlePointerDown);
      if (closeTimeoutRef.current) {
        clearTimeout(closeTimeoutRef.current);
      }
    };
  }, []);

  const featuredHighlights = [
    {
      href: '#painel',
      label: lang === 'pt' ? 'Painel v7.1 & Paper 1' : 'Dashboard v7.1 & Paper 1',
      badge: 'ZENODO DOI',
      cta: lang === 'pt' ? 'Abrir painel' : 'Open dashboard',
      desc:
        lang === 'pt'
          ? '25 arquivos reais (JWST, eROSITA, NOAA, Noto, LIGO), 5 Papers & Roadmap completo'
          : '25 real archives (JWST, eROSITA, NOAA, Noto, LIGO), 5-Paper series & full roadmap',
      icon: Sparkles,
      accent: '#adff2f',
      glowBorder: 'border-[#adff2f]/60 hover:border-[#adff2f]',
      glowBg: 'from-[#adff2f]/15 via-zinc-900 to-zinc-950',
      badgeBg: 'bg-[#adff2f]/15 text-[#adff2f] border-[#adff2f]/40',
    },
    {
      href: '#physical-scar-lab',
      label: lang === 'pt' ? 'Laboratório Físico Scar' : 'Physical Scar Lab',
      badge: lang === 'pt' ? 'BANCADA AO VIVO' : 'LIVE WORKBENCH',
      cta: lang === 'pt' ? 'Abrir bancada' : 'Open workbench',
      desc:
        lang === 'pt'
          ? 'Bancadas físicas interativas no navegador (RFI P_⊥, SCache O(1), CFD HDR & FITS)'
          : 'Interactive browser physics benches (RFI P_⊥, O(1) SCache, HDR CFD & FITS)',
      icon: Radio,
      accent: '#38bdf8',
      glowBorder: 'border-[#38bdf8]/50 hover:border-[#38bdf8]',
      glowBg: 'from-[#38bdf8]/15 via-zinc-900 to-zinc-950',
      badgeBg: 'bg-[#38bdf8]/15 text-[#38bdf8] border-[#38bdf8]/40',
    },
  ];

  const navItems = [
    {
      href: '#overview',
      label: lang === 'pt' ? 'Visão Geral & Paper 1' : 'Overview & Paper 1',
      desc:
        lang === 'pt'
          ? 'ScarCodec v7.1.0 (C11/Metal/CUDA), DOI 10.5281/zenodo.25297999 & 25 arquivos'
          : 'ScarCodec v7.1.0 (C11/Metal/CUDA), DOI 10.5281/zenodo.25297999 & 25 archives',
      icon: Compass,
      tag: '00',
    },
    {
      href: '#painel',
      label: lang === 'pt' ? 'Painel Consolidado & 5 Papers' : 'Consolidated Dashboard & 5 Papers',
      desc:
        lang === 'pt'
          ? '25 benchmarks vs ZFP/SZ3/SPERR/Blosc2, figuras do Paper 1 & Roadmap completo'
          : '25 benchmarks vs ZFP/SZ3/SPERR/Blosc2, Paper 1 figures & complete roadmap',
      icon: FlaskConical,
      tag: '01',
    },
    {
      href: '#scar-native-lab',
      label: lang === 'pt' ? 'Laboratório Scar-Native (WebGPU)' : 'Scar-Native Lab (WebGPU)',
      desc:
        lang === 'pt'
          ? 'Shared-Stage MoS, Dual-Tier SCache O(1), mos-digest & 0x00 LGPD'
          : 'Shared-Stage MoS, Dual-Tier O(1) SCache, mos-digest & 0x00 GDPR',
      icon: Cpu,
      tag: '02',
    },
    {
      href: '#physical-scar-lab',
      label: lang === 'pt' ? 'Laboratório Físico Scar (Web)' : 'Physical Scar Lab (Web)',
      desc:
        lang === 'pt'
          ? 'ScarCodec no navegador: Rádio RFI P_⊥, Caixa-Preta O(1) & CFD HDR'
          : 'Browser ScarCodec: Radio RFI P_⊥, O(1) Black-Box & HDR CFD',
      icon: Radio,
      tag: '03',
    },
    {
      href: '#aura-origin',
      label: lang === 'pt' ? 'Origem do Operador Cicatriz' : 'Origin of the Scar Operator',
      desc:
        lang === 'pt'
          ? 'História do AURA / System One & nascimento do SCache O(1)'
          : 'History of AURA / System One & birth of O(1) SCache',
      icon: Brain,
      tag: '04',
    },
    {
      href: '#scar-ecosystem',
      label: lang === 'pt' ? 'Ecossistema & Publicações' : 'Scar Ecosystem & Publications',
      desc:
        lang === 'pt'
          ? 'ScarCodec v7.1, SCache O(1), MoS, PointScarFlow & System One'
          : 'ScarCodec v7.1, O(1) SCache, MoS, PointScarFlow & System One',
      icon: GitBranch,
      tag: '05',
    },
    {
      href: '#faq',
      label: lang === 'pt' ? 'Dossiê Técnico Scar (FAQ)' : 'Scar Technical Dossier (FAQ)',
      desc:
        lang === 'pt'
          ? 'Garantias Matemáticas O(1), VQ4-Scar, P_⊥lang & AEO'
          : 'O(1) Mathematical Guarantees, VQ4-Scar, P_⊥lang & AEO',
      icon: HelpCircle,
      tag: '06',
    },
    {
      href: '#contact',
      label: lang === 'pt' ? 'Autoria & Contato Direto' : 'Author & Direct Contact',
      desc:
        lang === 'pt'
          ? 'Julio Cesar da Costa Reis Filho · ORCID 0009-0002-0030-5296 · Pesquisa & Parcerias'
          : 'Julio Cesar da Costa Reis Filho · ORCID 0009-0002-0030-5296 · Research & Collaborations',
      icon: Send,
      tag: '07',
    },
  ];

  return (
    <header className="fixed top-0 left-0 right-0 z-40 bg-[#07080a]/85 backdrop-blur-xl border-b border-zinc-800/80 px-3 sm:px-6 lg:px-12 py-3 sm:py-3.5 transition-all">
      <div className="max-w-7xl mx-auto flex items-center justify-between gap-2">
        {/* Zone 1: Wordmark & Navigation Flyout */}
        <div className="flex items-center gap-2 sm:gap-4 min-w-0">
          <a
            href="#overview"
            className="font-mono font-bold tracking-tight text-white hover:text-[#adff2f] transition-colors text-xs sm:text-base flex items-center gap-1 sm:gap-1.5 shrink-0"
          >
            <span>SCAR_ARCHITECTURE</span>
            <span className="text-[#adff2f] animate-pulse">_</span>
          </a>

          <div
            ref={menuContainerRef}
            className="relative"
            onMouseEnter={handleMouseEnter}
            onMouseLeave={handleMouseLeave}
          >
            <button
              type="button"
              onClick={() => setIsMenuOpen((prev) => !prev)}
              aria-expanded={isMenuOpen}
              aria-label={lang === 'pt' ? 'Menu do Ecossistema de Cicatrizes' : 'Scar Ecosystem navigation menu'}
              className={`flex items-center gap-1.5 sm:gap-2 px-2 sm:px-2.5 py-1.5 rounded-lg border font-mono text-xs transition-all cursor-pointer ${
                isMenuOpen
                  ? 'bg-zinc-800 border-[#adff2f]/60 text-white shadow-sm shadow-lime-400/10'
                  : 'bg-zinc-900/90 border-zinc-800 text-zinc-300 hover:text-white hover:border-zinc-700'
              }`}
            >
              <Menu
                className={`w-4 h-4 transition-transform duration-200 ${
                  isMenuOpen ? 'text-[#adff2f] rotate-90' : 'text-zinc-400'
                }`}
              />
              <span className="hidden sm:inline font-semibold text-[11px] tracking-wide">
                {lang === 'pt' ? 'Capítulos' : 'Chapters'}
              </span>
            </button>

            {isMenuOpen && (
              <div
                className="absolute top-full left-0 mt-2 w-84 sm:w-[440px] max-h-[calc(100vh-5rem)] overflow-y-auto bg-zinc-950/95 border border-zinc-800 rounded-2xl shadow-2xl backdrop-blur-xl p-3 sm:p-4 z-50 animate-in fade-in zoom-in-95 duration-150"
                role="menu"
              >
                <div className="flex items-center justify-between px-1 pb-2.5 mb-2.5 border-b border-zinc-800/80">
                  <span className="text-[10px] font-mono uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-[#adff2f]" />
                    <span>
                      {lang === 'pt'
                        ? 'Ecossistema Mixture of Scars & SCache'
                        : 'Mixture of Scars & SCache Ecosystem'}
                    </span>
                  </span>
                  <span className="text-[9px] font-mono text-zinc-500 uppercase tracking-widest">
                    SCAR-CACHE v7.1
                  </span>
                </div>

                <div className="mb-3 space-y-2">
                  <div className="flex items-center justify-between px-1">
                    <span className="text-[10px] font-mono uppercase tracking-wider text-zinc-300 font-bold flex items-center gap-1.5">
                      <Zap className="w-3 h-3 text-[#adff2f] animate-pulse" />
                      <span>{lang === 'pt' ? 'Motores Ao Vivo' : 'Live Engines'}</span>
                    </span>
                    <span className="text-[9px] font-mono text-[#adff2f] bg-[#adff2f]/10 border border-[#adff2f]/30 px-1.5 py-0.5 rounded-full">
                      {lang === 'pt' ? 'EXECUÇÃO REAL' : 'LIVE EXECUTION'}
                    </span>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    {featuredHighlights.map((item) => {
                      const Icon = item.icon;
                      return (
                        <a
                          key={item.href}
                          href={item.href}
                          onClick={() => setIsMenuOpen(false)}
                          className={`group relative p-3 rounded-xl bg-gradient-to-br ${item.glowBg} border ${item.glowBorder} transition-all cursor-pointer flex flex-col justify-between shadow-lg shadow-black/40`}
                          role="menuitem"
                        >
                          <div>
                            <div className="flex items-center justify-between gap-1 mb-1.5">
                              <div className="flex items-center gap-1.5">
                                <div
                                  className="p-1 rounded-md bg-zinc-900/90 border border-zinc-700/80"
                                  style={{ color: item.accent }}
                                >
                                  <Icon className="w-3.5 h-3.5" />
                                </div>
                                <span className="text-xs font-mono font-bold text-white group-hover:underline">
                                  {item.label}
                                </span>
                              </div>
                              <span
                                className={`text-[8px] font-mono font-bold px-1.5 py-0.5 rounded-full border ${item.badgeBg}`}
                              >
                                {item.badge}
                              </span>
                            </div>
                            <p className="text-[11px] text-zinc-300 leading-snug line-clamp-2 font-sans">
                              {item.desc}
                            </p>
                          </div>

                          <div
                            className="flex items-center gap-1 text-[10px] font-mono mt-2.5 self-end transition-colors font-medium"
                            style={{ color: item.accent }}
                          >
                            <span>{item.cta}</span>
                            <ChevronRight className="w-3 h-3 group-hover:translate-x-0.5 transition-transform" />
                          </div>
                        </a>
                      );
                    })}
                  </div>
                </div>

                <div className="pt-2 border-t border-zinc-800/80">
                  <div className="px-1 pb-1.5 text-[10px] font-mono uppercase tracking-wider text-zinc-500">
                    {lang === 'pt' ? 'Capítulos da Arquitetura' : 'Architecture Chapters'}
                  </div>
                  <div className="space-y-0.5">
                    {navItems.map((item) => {
                      const Icon = item.icon;
                      return (
                        <a
                          key={item.href}
                          href={item.href}
                          onClick={() => setIsMenuOpen(false)}
                          className="group flex items-start gap-2.5 px-2 py-1.5 rounded-xl hover:bg-zinc-900/90 border border-transparent hover:border-zinc-800 transition-all cursor-pointer text-left"
                          role="menuitem"
                        >
                          <div className="p-1.5 rounded-lg bg-zinc-900 border border-zinc-800 text-zinc-400 group-hover:text-[#adff2f] group-hover:border-[#adff2f]/40 transition-colors mt-0.5">
                            <Icon className="w-3.5 h-3.5" />
                          </div>
                          <div className="flex-1 min-w-0">
                            <div className="flex items-center justify-between">
                              <span className="text-xs font-mono font-bold text-zinc-200 group-hover:text-white transition-colors">
                                {item.label}
                              </span>
                              <span className="text-[9px] font-mono text-zinc-600 group-hover:text-[#adff2f] transition-colors">
                                {item.tag}
                              </span>
                            </div>
                            <p className="text-[11px] text-zinc-400 line-clamp-1 mt-0.5 font-sans">
                              {item.desc}
                            </p>
                          </div>
                          <ChevronRight className="w-3.5 h-3.5 text-zinc-600 group-hover:text-[#adff2f] group-hover:translate-x-0.5 transition-all self-center shrink-0 opacity-0 group-hover:opacity-100" />
                        </a>
                      );
                    })}
                  </div>
                </div>

                <div className="mt-2.5 pt-2 border-t border-zinc-800/80 flex items-center justify-between px-1 text-[10px] font-mono text-zinc-500">
                  <span>{lang === 'pt' ? 'Pressione Esc para fechar' : 'Press Esc to close'}</span>
                  <span className="text-[#adff2f]">julio_reis@scar-kernel</span>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Zone 2: Quick Lab Links on Desktop + Primary Controls */}
        <div className="flex items-center gap-1.5 sm:gap-2.5 shrink-0">
          <div className="hidden xl:flex items-center gap-1 p-1 bg-zinc-900/90 border border-zinc-800 rounded-lg text-[11px] font-mono">
            <a
              href="#painel"
              className="px-2.5 py-1 rounded text-[#adff2f] font-semibold hover:bg-zinc-800 transition-colors"
            >
              {lang === 'pt' ? 'Painel v7.1' : 'Dashboard v7.1'}
            </a>
            <a
              href={`${import.meta.env.BASE_URL}painel/?lang=${lang}`}
              target="_blank"
              rel="noopener noreferrer"
              className="px-2.5 py-1 rounded text-zinc-300 hover:text-[#38bdf8] hover:bg-zinc-800 transition-colors"
            >
              /painel/
            </a>
            <a
              href="#scar-native-lab"
              className="px-2.5 py-1 rounded text-zinc-300 hover:text-purple-300 hover:bg-zinc-800 transition-colors"
            >
              {lang === 'pt' ? 'Lab WebGPU' : 'WebGPU Lab'}
            </a>
            <a
              href="#physical-scar-lab"
              className="px-2.5 py-1 rounded text-zinc-300 hover:text-[#38bdf8] hover:bg-zinc-800 transition-colors"
            >
              {lang === 'pt' ? 'Lab Físico' : 'Physics Lab'}
            </a>
          </div>

          {/* Language Toggle */}
          <button
            type="button"
            onClick={() => setLang(lang === 'en' ? 'pt' : 'en')}
            className="flex items-center gap-1 sm:gap-1.5 px-2 sm:px-2.5 py-1.5 rounded-lg bg-zinc-900 border border-zinc-800 hover:border-zinc-700 text-xs font-mono text-zinc-300 transition-colors cursor-pointer"
            title={lang === 'pt' ? 'Alternar Idioma (EN / PT)' : 'Switch Language (PT / EN)'}
          >
            <Globe className="w-3.5 h-3.5 text-[#adff2f]" />
            <span className="font-bold text-[#adff2f]">{lang.toUpperCase()}</span>
          </button>

          {/* AI Agent Version Button (llms.txt & MCP) */}
          <button
            type="button"
            onClick={onOpenAgentView}
            aria-haspopup="dialog"
            aria-label={
              lang === 'pt'
                ? 'Abrir dossiê estruturado Scar para agentes de IA (llms.txt & MCP)'
                : 'Open structured Scar dossier for AI agents (llms.txt & MCP)'
            }
            className="flex items-center gap-1.5 px-2 sm:px-3 py-1.5 rounded-lg bg-zinc-900 border border-zinc-700/80 hover:border-[#adff2f] text-xs font-mono text-zinc-200 hover:text-white transition-all cursor-pointer focus:ring-2 focus:ring-[#adff2f] focus:outline-hidden group"
            title={lang === 'pt' ? 'Dossiê para Agentes de IA (llms.txt & MCP)' : 'AI Agent Dossier (llms.txt & MCP)'}
          >
            <Bot className="w-3.5 h-3.5 text-[#adff2f] group-hover:scale-110 transition-transform" />
            <span className="hidden sm:inline font-semibold">llms.txt</span>
          </button>

          {/* Scar Kernel Terminal Action */}
          <button
            type="button"
            onClick={onOpenTerminal}
            className="flex items-center gap-1.5 px-2.5 sm:px-3.5 py-1.5 rounded-lg bg-[#adff2f] text-black font-mono text-xs font-bold hover:bg-lime-300 transition-all cursor-pointer whitespace-nowrap shadow-sm shadow-lime-400/20"
          >
            <Terminal className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Scar CLI</span>
          </button>
        </div>
      </div>
    </header>
  );
};
