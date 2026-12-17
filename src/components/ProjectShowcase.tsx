import React, { useState, useEffect, useRef } from 'react';
import { ProjectData, getProjects } from '../data/portfolio-data';
import {
  ExternalLink,
  Github,
  FileText,
  Check,
  Copy,
  PlayCircle,
  Sparkles,
  FlaskConical,
} from 'lucide-react';

interface ProjectShowcaseProps {
  lang?: 'en' | 'pt';
}

export const ProjectShowcase: React.FC<ProjectShowcaseProps> = ({ lang = 'en' }) => {
  const [filter, setFilter] = useState<'all' | 'foundation_llm' | 'spatial_physical' | 'embodied_origin'>('all');
  const [activeProjectModal, setActiveProjectModal] = useState<ProjectData | null>(null);
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const projects = getProjects(lang);
  const filteredProjects = projects.filter((p) => filter === 'all' || p.category === filter);
  const activeProject = activeProjectModal
    ? projects.find((p) => p.id === activeProjectModal.id) ?? activeProjectModal
    : null;

  const cloneCmd = 'git clone https://github.com/byte-od/mixture-of-scars.git';

  useEffect(() => {
    return () => {
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (!activeProject) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setActiveProjectModal(null);
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [activeProject]);

  const copyToClipboard = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedCmd(text);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopiedCmd(null), 2000);
    } catch {
      // Clipboard fallback
    }
  };

  const getAnchorLabel = (anchor: string) => {
    if (anchor === '#painel') {
      return lang === 'pt' ? 'Abrir Painel nesta Página' : 'Open Dashboard on This Page';
    }
    if (anchor === '#aura-origin') {
      return lang === 'pt' ? 'Ler Origem nesta Página' : 'Read Origin on This Page';
    }
    return lang === 'pt' ? 'Testar no Lab Ao Vivo Nesta Página' : 'Test in Live Lab on This Page';
  };

  const getDoiBadge = (url: string) => {
    if (url.includes('25297999')) {
      return {
        short: 'Paper 1 DOI',
        long: lang === 'pt' ? 'Paper 1 Zenodo DOI' : 'Paper 1 Zenodo DOI',
        title: lang === 'pt' ? 'Abrir Paper 1 no Zenodo (DOI 10.5281/zenodo.25297999)' : 'Open Paper 1 on Zenodo (DOI 10.5281/zenodo.25297999)',
      };
    }
    if (url.includes('25334547')) {
      return {
        short: 'Paper 0 DOI',
        long: 'Paper 0 Zenodo DOI',
        title: lang === 'pt' ? 'Abrir Paper 0 no Zenodo (DOI 10.5281/zenodo.25334547)' : 'Open Paper 0 on Zenodo (DOI 10.5281/zenodo.25334547)',
      };
    }
    if (url.includes('25308166')) {
      return {
        short: 'Paper 0.1 DOI',
        long: 'Paper 0.1 Zenodo DOI',
        title: lang === 'pt' ? 'Abrir Paper 0.1 no Zenodo (DOI 10.5281/zenodo.25308166)' : 'Open Paper 0.1 on Zenodo (DOI 10.5281/zenodo.25308166)',
      };
    }
    return {
      short: 'MoS DOI',
      long: lang === 'pt' ? 'Preprint Histórico MoS DOI' : 'Historical MoS Preprint DOI',
      title: lang === 'pt' ? 'Abrir Preprint Histórico MoS no Zenodo (DOI 10.5281/zenodo.24172784)' : 'Open Historical MoS Preprint on Zenodo (DOI 10.5281/zenodo.24172784)',
    };
  };

  return (
    <div className="space-y-8">
      {/* Filter Tabs & Canonical Clone Command */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-zinc-900 border border-zinc-800 rounded-lg">
          <button
            type="button"
            onClick={() => setFilter('all')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
              filter === 'all' ? 'bg-zinc-800 text-white shadow-xs' : 'text-zinc-400 hover:text-white'
            }`}
          >
            {lang === 'pt' ? 'Todo o Ecossistema Scar' : 'All Scar Systems'} ({projects.length})
          </button>
          <button
            type="button"
            onClick={() => setFilter('foundation_llm')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
              filter === 'foundation_llm' ? 'bg-zinc-800 text-[#adff2f] shadow-xs' : 'text-zinc-400 hover:text-white'
            }`}
          >
            {lang === 'pt' ? 'Motores LLM & SCache' : 'Foundation & LLM'}
          </button>
          <button
            type="button"
            onClick={() => setFilter('spatial_physical')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
              filter === 'spatial_physical' ? 'bg-zinc-800 text-[#38bdf8] shadow-xs' : 'text-zinc-400 hover:text-white'
            }`}
          >
            {lang === 'pt' ? 'Fluxo 3D & ScarCodec Físico' : '3D Flow & Physical Codec'}
          </button>
          <button
            type="button"
            onClick={() => setFilter('embodied_origin')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
              filter === 'embodied_origin' ? 'bg-zinc-800 text-[#c4b5fd] shadow-xs' : 'text-zinc-400 hover:text-white'
            }`}
          >
            {lang === 'pt' ? 'Origem RL (AURA 34,8 KB)' : 'RL Origin (AURA 34.8 KB)'}
          </button>
        </div>

        <div className="flex items-center gap-2 text-xs font-mono bg-zinc-900/80 border border-zinc-800 px-3 py-1.5 rounded-lg text-zinc-300 max-w-full min-w-0">
          <span className="text-zinc-500 shrink-0">$</span>
          <span className="truncate min-w-0">{cloneCmd}</span>
          <button
            type="button"
            onClick={() => copyToClipboard(cloneCmd)}
            className="text-zinc-400 hover:text-[#adff2f] transition-colors ml-1 cursor-pointer shrink-0"
            title={lang === 'pt' ? 'Copiar comando git clone' : 'Copy git clone command'}
          >
            {copiedCmd === cloneCmd ? (
              <Check className="w-3.5 h-3.5 text-[#adff2f]" />
            ) : (
              <Copy className="w-3.5 h-3.5" />
            )}
          </button>
        </div>
      </div>

      {/* Scar Pillars Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {filteredProjects.map((project) => (
          <div
            key={project.id}
            className={`group flex flex-col justify-between p-6 rounded-2xl transition-all duration-200 hover:-translate-y-1 shadow-lg ${
              project.featured
                ? 'bg-gradient-to-b from-zinc-900/95 via-zinc-950/90 to-zinc-950 border-2 border-[#adff2f]/70 shadow-[0_0_35px_rgba(173,255,47,0.12)] relative'
                : 'bg-zinc-950/70 border border-zinc-800/80 hover:border-zinc-700'
            }`}
          >
            <div>
              <div className="flex items-center justify-between gap-2 mb-3">
                <span
                  className={`text-[11px] font-mono flex items-center gap-1.5 ${
                    project.featured ? 'text-[#adff2f] font-bold' : 'text-zinc-400'
                  }`}
                >
                  {project.featured && <Sparkles className="w-3.5 h-3.5 text-[#adff2f] animate-pulse" />}
                  {project.badge}
                </span>
                <div className="flex items-center gap-1.5">
                  {project.paperUrl && (() => {
                    const doi = getDoiBadge(project.paperUrl);
                    return (
                      <a
                        href={project.paperUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="flex items-center gap-1 px-2 py-0.5 rounded bg-sky-500/15 text-[#38bdf8] border border-sky-400/35 text-[10px] font-mono font-bold hover:bg-sky-500/25 transition-colors whitespace-nowrap"
                        title={doi.title}
                      >
                        <FileText className="w-3 h-3" />
                        <span>{doi.short}</span>
                      </a>
                    );
                  })()}
                  {project.colabUrl && (
                    <a
                      href={project.colabUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="flex items-center gap-1 px-2 py-0.5 rounded bg-[#adff2f]/15 text-[#adff2f] border border-[#adff2f]/40 text-[10px] font-mono font-bold hover:bg-[#adff2f]/25 transition-colors"
                      title={lang === 'pt' ? 'Abrir Teste Ao Vivo no Google Colab' : 'Launch Live Test on Google Colab'}
                    >
                      <PlayCircle className="w-3 h-3" />
                      <span>Colab</span>
                    </a>
                  )}
                  {project.githubUrl && (
                    <a
                      href={project.githubUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="text-zinc-500 hover:text-white transition-colors p-1"
                      title={lang === 'pt' ? 'Repositório no GitHub' : 'GitHub Repository'}
                    >
                      <Github className="w-4 h-4" />
                    </a>
                  )}
                </div>
              </div>

              <h4 className="text-lg font-bold text-white group-hover:text-[#adff2f] transition-colors">
                {project.title}
              </h4>

              {project.specs && (
                <div className="text-[11px] font-mono text-[#38bdf8] mt-1 mb-3">{project.specs}</div>
              )}

              <p className="text-xs text-zinc-400 leading-relaxed mb-4">{project.summary}</p>

              {project.metrics && (
                <div className="grid grid-cols-2 gap-2 my-3 p-2.5 bg-zinc-900/50 rounded-lg border border-zinc-800">
                  {project.metrics.slice(0, 2).map((m) => (
                    <div key={m.label} className="flex flex-col">
                      <span className="text-[10px] font-mono text-zinc-500">{m.label}</span>
                      <span className="text-xs font-mono font-bold text-zinc-200 tabular-nums">{m.value}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="pt-4 border-t border-zinc-800 mt-2">
              <div className="flex flex-wrap gap-1.5 mb-3">
                {project.techStack.slice(0, 4).map((tech) => (
                  <span
                    key={tech}
                    className="text-[10px] font-mono text-zinc-400 bg-zinc-900 px-2 py-0.5 rounded border border-zinc-800"
                  >
                    {tech}
                  </span>
                ))}
                {project.techStack.length > 4 && (
                  <span className="text-[10px] font-mono text-zinc-600 px-1 py-0.5">
                    +{project.techStack.length - 4}
                  </span>
                )}
              </div>

              {project.labAnchor && (
                <a
                  href={project.labAnchor}
                  className="w-full text-xs font-mono py-2 rounded-lg bg-[#adff2f] hover:bg-lime-300 text-black font-bold transition-all flex items-center justify-center gap-1.5 shadow-md shadow-lime-400/10 mb-2 cursor-pointer"
                >
                  <FlaskConical className="w-3.5 h-3.5" />
                  <span>{getAnchorLabel(project.labAnchor)}</span>
                </a>
              )}

              {!project.labAnchor && project.colabUrl && (
                <a
                  href={project.colabUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="w-full text-xs font-mono py-2 rounded-lg bg-[#adff2f] hover:bg-lime-300 text-black font-bold transition-all flex items-center justify-center gap-1.5 shadow-md shadow-lime-400/10 mb-2 cursor-pointer"
                >
                  <PlayCircle className="w-3.5 h-3.5" />
                  <span>{lang === 'pt' ? 'Abrir Notebook no Colab' : 'Open Notebook on Colab'}</span>
                </a>
              )}

              <button
                type="button"
                onClick={() => setActiveProjectModal(project)}
                className="w-full text-xs font-mono py-2 rounded-lg bg-zinc-900 hover:bg-zinc-800 text-zinc-300 hover:text-white border border-zinc-800 transition-colors flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <span>{lang === 'pt' ? 'Ver Matemática & Especificação' : 'Inspect Math & Specification'}</span>
                <ExternalLink className="w-3 h-3" />
              </button>
            </div>
          </div>
        ))}
      </div>

      {/* Project Detail Modal */}
      {activeProject && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="project-modal-title"
          className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-md animate-in fade-in duration-200"
          onClick={(e) => {
            if (e.target === e.currentTarget) setActiveProjectModal(null);
          }}
        >
          <div className="relative w-full max-w-2xl bg-zinc-950 border border-zinc-700 rounded-2xl p-6 lg:p-8 shadow-2xl max-h-[90vh] overflow-y-auto">
            <div className="flex items-start justify-between pb-4 border-b border-zinc-800">
              <div>
                <span className="text-xs font-mono text-[#adff2f]">{activeProject.badge}</span>
                <h3 id="project-modal-title" className="text-2xl font-bold text-white mt-1">
                  {activeProject.title}
                </h3>
                {activeProject.specs && (
                  <p className="text-xs font-mono text-[#38bdf8] mt-0.5">{activeProject.specs}</p>
                )}
              </div>
              <button
                type="button"
                onClick={() => setActiveProjectModal(null)}
                aria-label={lang === 'pt' ? 'Fechar janela' : 'Close dialog'}
                className="text-zinc-400 hover:text-white p-2 rounded-lg hover:bg-zinc-900 transition-colors cursor-pointer"
                title={lang === 'pt' ? 'Fechar' : 'Close'}
              >
                ✕
              </button>
            </div>

            <div className="py-6 space-y-6">
              <div>
                <h5 className="text-xs font-mono uppercase text-zinc-500 tracking-wider mb-2">
                  {lang === 'pt' ? 'Resumo Executivo' : 'Executive Summary'}
                </h5>
                <p className="text-sm text-zinc-300 leading-relaxed">{activeProject.summary}</p>
              </div>

              <div>
                <h5 className="text-xs font-mono uppercase text-zinc-500 tracking-wider mb-2">
                  {lang === 'pt' ? 'Garantias Algorítmicas & Resultados Verificados' : 'Algorithmic Guarantees & Verified Results'}
                </h5>
                <ul className="space-y-2">
                  {activeProject.details.map((detail, idx) => (
                    <li key={idx} className="text-xs text-zinc-300 flex items-start gap-2 leading-relaxed">
                      <span className="text-[#adff2f] font-mono mt-0.5">▹</span>
                      <span>{detail}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div>
                <h5 className="text-xs font-mono uppercase text-zinc-500 tracking-wider mb-2">
                  {lang === 'pt' ? 'Operadores & Stack' : 'Operators & Stack'}
                </h5>
                <div className="flex flex-wrap gap-1.5">
                  {activeProject.techStack.map((tech) => (
                    <span
                      key={tech}
                      className="text-xs font-mono text-zinc-300 bg-zinc-900 border border-zinc-800 px-2.5 py-1 rounded"
                    >
                      {tech}
                    </span>
                  ))}
                </div>
              </div>
            </div>

            <div className="pt-4 border-t border-zinc-800 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                {activeProject.labAnchor && (
                  <a
                    href={activeProject.labAnchor}
                    onClick={() => setActiveProjectModal(null)}
                    className="flex items-center gap-2 px-4 py-2 bg-[#adff2f] text-black font-mono text-xs font-bold rounded-lg hover:bg-lime-300 transition-colors shadow-lg shadow-lime-400/10 cursor-pointer"
                  >
                    <FlaskConical className="w-4 h-4" />
                    <span>{getAnchorLabel(activeProject.labAnchor)}</span>
                  </a>
                )}
                {activeProject.paperUrl && (() => {
                  const doi = getDoiBadge(activeProject.paperUrl);
                  return (
                    <a
                      href={activeProject.paperUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="flex items-center gap-2 px-4 py-2 bg-sky-500/15 text-[#38bdf8] border border-sky-400/40 font-mono text-xs font-bold rounded-lg hover:bg-sky-500/25 transition-colors cursor-pointer"
                    >
                      <FileText className="w-4 h-4" />
                      <span>{doi.long}</span>
                    </a>
                  );
                })()}
                {activeProject.colabUrl && (
                  <a
                    href={activeProject.colabUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="flex items-center gap-2 px-4 py-2 bg-zinc-900 text-[#adff2f] border border-[#adff2f]/40 font-mono text-xs font-bold rounded-lg hover:bg-zinc-800 transition-colors cursor-pointer"
                  >
                    <PlayCircle className="w-4 h-4" />
                    <span>Google Colab</span>
                  </a>
                )}
                {activeProject.githubUrl && (
                  <a
                    href={activeProject.githubUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="flex items-center gap-2 px-4 py-2 bg-white text-black font-mono text-xs font-bold rounded-lg hover:bg-zinc-200 transition-colors cursor-pointer"
                  >
                    <Github className="w-4 h-4" />
                    <span>{lang === 'pt' ? 'Ver no GitHub' : 'View on GitHub'}</span>
                  </a>
                )}
              </div>

              <button
                type="button"
                onClick={() => setActiveProjectModal(null)}
                className="text-xs font-mono text-zinc-400 hover:text-white px-4 py-2 rounded-lg border border-zinc-800 hover:bg-zinc-900 transition-colors cursor-pointer"
              >
                {lang === 'pt' ? 'Fechar' : 'Close'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
