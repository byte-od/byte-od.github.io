import React, { useState } from 'react';
import { HelpCircle, ChevronDown, Sparkles, CheckCircle2, Terminal } from 'lucide-react';

interface FaqItem {
  id: string;
  questionEn: string;
  questionPt: string;
  categoryEn: string;
  categoryPt: string;
  directAnswerEn: string;
  directAnswerPt: string;
  detailsEn: string[];
  detailsPt: string[];
}

const FAQ_ITEMS: FaqItem[] = [
  {
    id: 'mos-and-scache',
    categoryEn: 'MoS & SCache O(1)',
    categoryPt: 'MoS & SCache O(1)',
    questionEn: 'What are Mixture of Scars (MoS) and Associative SCache O(1), and how do they eliminate the VRAM bottleneck?',
    questionPt: 'O que são o Mixture of Scars (MoS) e o SCache Associativo O(1), e como eles eliminam o gargalo de VRAM?',
    directAnswerEn:
      'Mixture of Scars (MoS) decouples model parameter count from GPU VRAM by decomposing weights into directional VQ4/INT4 bases plus low-rank residual scars streamed sequentially per layer group, while SCache O(1) replaces linear O(T) KV Cache growth with a constant-byte associative memory (34.8 KB in L1 / Δ = +0 B across infinite context).',
    directAnswerPt:
      'O Mixture of Scars (MoS) desacopla o tamanho do modelo da VRAM ao decompor pesos em bases vetoriais VQ4/INT4 mais cicatrizes residuais de posto baixo transmitidas sequencialmente por grupos de camadas, enquanto o SCache O(1) substitui o KV Cache linear O(T) por uma memória associativa de bytes constantes (34,8 KB em L1 / Δ = +0 B em qualquer horizonte T).',
    detailsEn: [
      '72.7B Single-GPU Execution: Streams all 80 layers of Qwen2.5-72B within <= 2.40 GB peak VRAM by freeing each quantized scar group immediately after forward execution.',
      'Exact Zero-Byte Context Growth: At 100,000 tokens, standard FP16 KV Cache consumes 32.77 GB; SCache O(1) maintains fixed Attention Sinks + Pre-RoPE Widrow-Hoff Associative Matrix W_scar + Circular Window with Δ = +0 B.',
      'External Competitive Validation: Verified on the Kaggle Name That LLM benchmark (0.625 public score) under strict <= 2.2 GB VRAM via Golden-Slice truncation and Tri-Compass.',
    ],
    detailsPt: [
      'Execução de 72,7B em GPU Única: Processa as 80 camadas do Qwen2.5-72B com pico estrito <= 2,40 GB de VRAM desalocando cada grupo de cicatrizes imediatamente após o passo forward.',
      'Crescimento Zero de Memória de Contexto: Em 100.000 tokens, o KV Cache FP16 padrão consome 32,77 GB; o SCache O(1) mantém Sinks + Matriz Associativa Widrow-Hoff pré-RoPE W_scar + Janela Circular com Δ = +0 B.',
      'Validação Competitiva Externa: Comprovado no benchmark Kaggle Name That LLM (score público 0,625) operando em <= 2,2 GB de VRAM via Golden-Slice e Tri-Compass.',
    ],
  },
  {
    id: 'scarnative-v6',
    categoryEn: 'ScarNativeLM v6.0 (Tabula Rasa)',
    categoryPt: 'ScarNativeLM v6.0 (Tabula Rasa)',
    questionEn: 'How does ScarNativeLM v6.0 eliminate post-training quantization shock (0.0000 KL)?',
    questionPt: 'Como o ScarNativeLM v6.0 elimina o choque de quantização pós-treino (0,0000 KL)?',
    directAnswerEn:
      'Instead of compressing a dense Gaussian pretrained model after training, ScarNativeLM v6.0 is pretrained 100% from scratch (step t = 0, zero nn.Linear layers) directly inside the discrete scar manifold using Shared-Stage D4-LUT256 VQ4-STE substrates, Directional ReLU INT4 MoS Scar Experts, and Chunkwise WY Dual-Tier O(1) SCache.',
    directAnswerPt:
      'Em vez de comprimir um modelo denso Gaussiano após o treino, o ScarNativeLM v6.0 é pré-treinado 100% do zero (passo t = 0, zero camadas nn.Linear) diretamente na variedade discreta de cicatrizes usando substratos Shared-Stage D4-LUT256 VQ4-STE, Especialistas MoS Direcionais ReLU INT4 e SCache Dual-Tier O(1) via Chunkwise WY.',
    detailsEn: [
      'Zero PTQ Shock: Because forward passes during pretraining already execute on exact D4-LUT256 codewords and INT4 low-rank factors, exporting to binary shards incurs 0.000000 KL divergence.',
      'End-to-End O(1) Attention Training: Parallel Chunkwise WY scan (12.63× speedup on A100) trains Surprise-Routed Micro-Pages + Widrow-Hoff W_scar directly in O(1) VRAM.',
      '26 Custom WebGPU WGSL 1.0 Shaders: Validated with cos > 0.99999 numerical parity against the reference C99/A100 implementation.',
    ],
    detailsPt: [
      'Zero Choque PTQ: Como o forward durante o pré-treino já opera sobre codewords exatos D4-LUT256 e fatores INT4, o empacotamento binário produz divergência 0,000000 KL.',
      'Treinamento O(1) Ponta a Ponta: O scan paralelo Chunkwise WY (12,63× mais rápido na A100) treina Micropáginas por Surpresa + Widrow-Hoff W_scar diretamente em VRAM O(1).',
      '26 Compute Shaders WebGPU WGSL 1.0: Paridade numérica cos > 0,99999 validada contra a implementação de referência em C99/A100.',
    ],
  },
  {
    id: 'pointscarflow-3d',
    categoryEn: 'PointScarFlow v1.0 (3D OT Flow)',
    categoryPt: 'PointScarFlow v1.0 (Fluxo 3D OT)',
    questionEn: 'How does PointScarFlow v1.0 generate continuous 3D point-cloud forms without a preset catalog?',
    questionPt: 'Como o PointScarFlow v1.0 gera formas 3D contínuas de pontos sem usar um catálogo pré-definido?',
    directAnswerEn:
      'PointScarFlow v1.0 is an 11.85M-parameter (3.87 MiB shard) Continuous 3D Optimal-Transport Rectified Flow model built 100% with ScarNativeLinear and executed by 12 custom WebGPU WGSL shaders in 86.45 ms on Apple M2, integrating 1,024 3D coordinates directly from language-invariant Layer-23 latents z_⊥lang.',
    directAnswerPt:
      'O PointScarFlow v1.0 é um gerador contínuo de Optimal-Transport Rectified Flow 3D com 11,85M parâmetros (shard de 3,87 MiB) construído 100% com ScarNativeLinear e executado por 12 shaders WGSL na WebGPU em 86,45 ms no Apple M2, integrando 1.024 coordenadas 3D diretamente a partir de latentes invariantes a idioma z_⊥lang da Camada 23.',
    detailsEn: [
      'Zero Hardcoded 3D Catalog: Every turn integrates dx/dt = v_θ(x_t, t, z_⊥lang) from a continuous Fibonacci sphere (t = 0) to t = 1 in 4 self-distilled Euler steps.',
      'O(N·M) Dual Cross-Attention: Couples N = 1,024 3D points with M = 32 learned geometric part tokens, avoiding O(N^2) quadratic attention blowup.',
      'Multilingual Geometric Invariance: Because conditioning comes from P_⊥lang, prompts in PT, EN, ES, and FR synthesize the same 3D geometry (cross-lingual shape cosine > 0.997, 7.51x Chamfer-L2 improvement over sphere baseline).',
    ],
    detailsPt: [
      'Zero Catálogo 3D Pré-Definido: Cada passo integra dx/dt = v_θ(x_t, t, z_⊥lang) da esfera contínua de Fibonacci (t = 0) até t = 1 em 4 passos autodestilados de Euler.',
      'Atenção Cruzada Dupla O(N·M): Acopla N = 1.024 pontos 3D a M = 32 partes geométricas induzidas sem explosão quadrática O(N^2).',
      'Invariância Geométrica Multilíngue: Como o condicionamento vem de P_⊥lang, entradas em PT, EN, ES e FR sintetizam a mesma variedade 3D (cosseno 3D multilíngue > 0,997 e melhora de 7,51× em Chamfer-L2).',
    ],
  },
  {
    id: 'p-perp-lang-and-gdpr',
    categoryEn: 'P_⊥lang & 0x00 GDPR ScarStore',
    categoryPt: 'P_⊥lang & ScarStore 0x00 LGPD/GDPR',
    questionEn: 'How do Language-Nullspace Cartridges (P_⊥lang) and < 0.2 ms 0x00 Unlearning work?',
    questionPt: 'Como funcionam os Cartuchos no Subespaço Nulo de Idioma (P_⊥lang) e o Desaprendizado 0x00 em < 0,2 ms?',
    directAnswerEn:
      'At the Golden Slice (2L/3), the orthogonal projector P_⊥lang = I − U_lang U_lang^T strips surface language syntax so a single compact INT4 cartridge streamed via HTTP 206 answers across PT, EN, ES, and FR — and overwriting its bytes with 0x00 physically erases that knowledge in < 0.2 ms (49.0 µs median for native .uscar v2 RAM mmap) with zero trunk damage.',
    directAnswerPt:
      'Na Golden Slice (2L/3), o projetor ortogonal P_⊥lang = I − U_lang U_lang^T remove a sintaxe superficial do idioma para que um único cartucho INT4 transmitido via HTTP 206 responda em PT, EN, ES e FR — e sobrescrever seus bytes com 0x00 apaga o fato em < 0,2 ms (mediana de 49,0 µs no .uscar v2 nativo em RAM mmap) sem tocar no tronco.',
    detailsEn: [
      'RFC 7233 HTTP 206 Partial Content: Zero cartridge payload bytes are downloaded upfront; only the exact 4 KB-aligned byte range of activated conceptual cartridges is fetched on demand.',
      'Closed-Form Zero-SGD Minting: In ScarNativeLM v6.0 (mos-digest), factual cartridges are solved analytically via Reduced-Rank Regression without running gradient descent on the frozen trunk.',
      'Out-of-Cone Epistemic Guard: When 0 ScarStore cartridges fire on an out-of-domain query, causal split telemetry prevents ungrounded confabulation.',
    ],
    detailsPt: [
      'RFC 7233 HTTP 206 Partial Content: Zero bytes de cartuchos são baixados no boot; apenas o intervalo exato alinhado a 4 KB do cartucho ativado é buscado sob demanda.',
      'Cunhagem Analítica Zero-SGD: No ScarNativeLM v6.0 (mos-digest), novos cartuchos factuais são resolvidos em forma fechada por Regressão de Posto Reduzido sem rodar SGD no tronco.',
      'Guarda Epistêmica Fora do Cone: Quando 0 cartuchos ScarStore disparam em consultas fora do escopo, o split causal impede confabulações.',
    ],
  },
  {
    id: 'scarcodec-and-aura',
    categoryEn: 'Paper 1 · ScarCodec v7.2.1 & SCache O(1)',
    categoryPt: 'Paper 1 · ScarCodec v7.2.1 & SCache O(1)',
    questionEn: 'How does ScarCodec v7.2.1 perform across the 25 public physical archives in Paper 1 (DOI 10.5281/zenodo.25297999)?',
    questionPt: 'Como o ScarCodec v7.2.1 se sai nos 25 arquivos públicos de física do Paper 1 (DOI 10.5281/zenodo.25297999)?',
    directAnswerEn:
      'Published on Zenodo as Paper 1 v4.0.0 (DOI 10.5281/zenodo.25297999, commit eb455b7) and shipped in Community Release v7.2.1 (with .npy v1/v2/v3 loader, scar-cli bench-file, CMake install/pkg-config & 60s Quickstart), ScarCodec is a zero-third-party-dependency native C11/SIMD, Apple Metal, and NVIDIA CUDA library validated across 25 SHA-256 public physical archives (82.85 MB, 1992–2026) with 21/21 adversarial gates / 47,393 native assertions and 0 failures.',
    directAnswerPt:
      'Publicado no Zenodo como Paper 1 v4.0.0 (DOI 10.5281/zenodo.25297999, commit eb455b7) e entregue na Release v7.2.1 (com carregador .npy v1/v2/v3, scar-cli bench-file, CMake install/pkg-config e Guia Rápido de 60s), o ScarCodec é uma biblioteca nativa em C11/SIMD, Apple Metal e NVIDIA CUDA sem dependências externas, validada em 25 arquivos públicos de física SHA-256 (82,85 MB, 1992–2026) com 21/21 gates adversariais / 47.393 asserções nativas e 0 falhas.',
    detailsEn: [
      '25 Public Archives (16 Classic v2 + 9 Modern v3): ScarCodec VQ4 achieves lower RMSE than ZFP 1.0.1 fixed-rate on 7/8 Classic v2 (1.10x–2.76x) and 8/8 Modern v3 datasets (1.40x–4.33x), reaching 4.67x lower RMSE and 157.2x lower X-ray peak error on SRG/eROSITA DR1 E8, 6.23x lower float64 LIGO O4a error, and 0.000000 °C land bleed (vs. 40.0 °C on NOAA v2.1 and 25.0–41.0 °C on NOAA v2).',
      'Built-In NaN Bitmask & 0.334 µs O(1) mmap Seek: Preserves 100% of raw 2D FITS NaNs in a single O(1)-seekable ScarBlockViewV6 container on 4/4 raw 2D archives where SPERR 0.8.5 aborts with SIGABRT on 5/5 raw-NaN files.',
      'GPU Throughput & Candid Scope: 141.9 GB/s device-resident kernel-only 2D decode on H100 (L2-hot, excluding PCIe) and 44.3 GB/s 3D spectral projection on L4, while candidly documenting where SZ3, SPERR, ZFP variable-rate, and C-Blosc2 remain superior.',
    ],
    detailsPt: [
      '25 Arquivos Públicos (16 Clássicos v2 + 9 Modernos v3): ScarCodec VQ4 supera o ZFP 1.0.1 (taxa fixa) em RMSE em 7/8 Clássicos v2 (1,10x–2,76x) e 8/8 Modernos v3 (1,40x–4,33x), atingindo 4,67x menor RMSE e 157,2x menor erro de pico em raios-X no SRG/eROSITA DR1 E8, 6,23x menor erro float64 no LIGO O4a e 0,000000 °C de sangramento (vs. 40,0 °C no NOAA v2.1 e 25,0–41,0 °C no NOAA v2).',
      'Máscara NaN Nativa & Busca O(1) mmap em 0,334 µs: Preserva 100% dos NaNs em 4/4 arquivos FITS 2D brutos em um único container ScarBlockViewV6 onde o SPERR 0.8.5 aborta com SIGABRT em 5/5 arquivos com NaN bruto.',
      'Vazão em GPU & Transparência de Escopo: 141,9 GB/s na decodificação 2D residente em H100 (kernel L2-hot, sem PCIe) e 44,3 GB/s em projeção espectral 3D na L4, documentando com rigor onde SZ3, SPERR, ZFP (taxa variável) e C-Blosc2 permanecem superiores.',
    ],
  },
  {
    id: 'author-and-contact',
    categoryEn: 'Authorship & Collaboration',
    categoryPt: 'Autoria & Colaboração',
    questionEn: 'Who created Scar-Cache and the Scar Architecture Ecosystem, and how can labs get in touch?',
    questionPt: 'Quem criou o Scar-Cache e o Ecossistema Scar, e como entrar em contato?',
    directAnswerEn:
      'The entire Scar-Cache / ScarCodec v7.2.1 and Scar Architecture Ecosystem (SCache O(1), MoS, PointScarFlow v1.0, and AURA / System One) is independently authored by Julio Cesar da Costa Reis Filho (Byte-OD, ORCID 0009-0002-0030-5296, Paper 1 Zenodo DOI 10.5281/zenodo.25297999, Software Archive v7.2.0 DOI 10.5281/zenodo.25393860). Reach out directly at reisfilho1116@gmail.com.',
    directAnswerPt:
      'Todo o ecossistema Scar-Cache / ScarCodec v7.2.1 e Arquitetura de Cicatrizes (SCache O(1), MoS, PointScarFlow v1.0 e AURA / System One) é desenvolvido de forma independente por Julio Cesar da Costa Reis Filho (Byte-OD, ORCID 0009-0002-0030-5296, Paper 1 Zenodo DOI 10.5281/zenodo.25297999, Arquivo de Software v7.2.0 DOI 10.5281/zenodo.25393860). Contato direto em reisfilho1116@gmail.com.',
    detailsEn: [
      'Direct Email: reisfilho1116@gmail.com',
      'ORCID: https://orcid.org/0009-0002-0030-5296',
      'Latest Release (v7.2.1): https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1',
      '60-Second Quickstart (EN): https://github.com/byte-od/mixture-of-scars/blob/main/docs/QUICKSTART_CODEC.md',
      'Software Archive Zenodo DOI (v7.2.0): https://doi.org/10.5281/zenodo.25393860',
      'Paper 1 Zenodo DOI (v4.0.0): https://doi.org/10.5281/zenodo.25297999',
      'Unified Research Dashboard: https://byte-od.github.io/painel/',
      'Canonical Open-Source Repository: https://github.com/byte-od/mixture-of-scars',
      'Historical AI/MoS Preprints (v1–v5): https://doi.org/10.5281/zenodo.24172784',
    ],
    detailsPt: [
      'E-mail Direto: reisfilho1116@gmail.com',
      'ORCID: https://orcid.org/0009-0002-0030-5296',
      'Release Atual (v7.2.1): https://github.com/byte-od/mixture-of-scars/releases/tag/v7.2.1',
      'Guia Rápido de 60s (PT-BR): https://github.com/byte-od/mixture-of-scars/blob/main/docs/QUICKSTART_CODEC.pt.md',
      'Arquivo de Software Zenodo DOI (v7.2.0): https://doi.org/10.5281/zenodo.25393860',
      'Paper 1 Zenodo DOI (v4.0.0): https://doi.org/10.5281/zenodo.25297999',
      'Painel Científico Unificado: https://byte-od.github.io/painel/',
      'Repositório Canônico de Código Aberto: https://github.com/byte-od/mixture-of-scars',
      'Preprints Históricos de IA/MoS (v1–v5): https://doi.org/10.5281/zenodo.24172784',
    ],
  },
];

interface FaqSectionProps {
  lang: 'en' | 'pt';
}

export const FaqSection: React.FC<FaqSectionProps> = ({ lang }) => {
  const [openIds, setOpenIds] = useState<Record<string, boolean>>({
    'scarcodec-and-aura': true,
    'mos-and-scache': true,
  });

  const toggleItem = (id: string) => {
    setOpenIds((prev) => ({
      ...prev,
      [id]: !prev[id],
    }));
  };

  const renderDetailLine = (detail: string) => {
    const urlMatch = detail.match(/(https?:\/\/\S+|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})/);
    if (!urlMatch || urlMatch.index === undefined) {
      return detail;
    }
    const target = urlMatch[0];
    const prefix = detail.slice(0, urlMatch.index);
    const suffix = detail.slice(urlMatch.index + target.length);
    const href = target.includes('@') && !target.startsWith('http') ? `mailto:${target}` : target;
    return (
      <>
        {prefix}
        <a
          href={href}
          target={href.startsWith('mailto:') ? undefined : '_blank'}
          rel={href.startsWith('mailto:') ? undefined : 'noopener noreferrer'}
          className="text-[#38bdf8] hover:underline break-all"
        >
          {target}
        </a>
        {suffix}
      </>
    );
  };

  return (
    <section id="faq" className="space-y-8 scroll-mt-24">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between border-b border-zinc-800 pb-4 gap-2">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-[#adff2f] uppercase tracking-wider">
            <HelpCircle className="w-3.5 h-3.5" />
            <span>{lang === 'pt' ? '05. Dossiê Técnico Scar & FAQ' : '05. Scar Technical Dossier & FAQ'}</span>
          </div>
          <h2 className="text-2xl sm:text-3xl font-black text-white tracking-tight mt-1">
            {lang === 'pt'
              ? 'Perguntas Frequentes sobre a Arquitetura de Cicatrizes'
              : 'Scar Architecture Frequently Asked Questions'}
          </h2>
        </div>
        <div className="flex items-center gap-2 text-xs font-mono text-zinc-400">
          <Sparkles className="w-3.5 h-3.5 text-[#38bdf8]" />
          <span>
            {lang === 'pt'
              ? 'C11/Metal/CUDA Nativo (21/21 gates · 47.393 asserções) & Lab Físico'
              : 'Native C11/Metal/CUDA (21/21 gates · 47,393 Assertions) & Physical Lab'}
          </span>
        </div>
      </div>

      <div className="space-y-4">
        {FAQ_ITEMS.map((item) => {
          const isOpen = !!openIds[item.id];
          const question = lang === 'pt' ? item.questionPt : item.questionEn;
          const directAnswer = lang === 'pt' ? item.directAnswerPt : item.directAnswerEn;
          const details = lang === 'pt' ? item.detailsPt : item.detailsEn;
          const category = lang === 'pt' ? item.categoryPt : item.categoryEn;

          return (
            <article
              key={item.id}
              className={`rounded-2xl border transition-all ${
                isOpen
                  ? 'bg-zinc-950/90 border-[#adff2f]/30 shadow-lg shadow-black/40'
                  : 'bg-zinc-950/40 border-zinc-800 hover:border-zinc-700'
              }`}
            >
              <button
                type="button"
                onClick={() => toggleItem(item.id)}
                aria-expanded={isOpen}
                className="w-full p-5 sm:p-6 text-left flex items-start justify-between gap-4 cursor-pointer"
              >
                <div className="space-y-1.5 flex-1">
                  <span className="inline-block text-[10px] font-mono uppercase tracking-wider text-[#38bdf8] bg-sky-950/40 border border-sky-800/40 px-2 py-0.5 rounded">
                    {category}
                  </span>
                  <h3 className="text-base sm:text-lg font-bold text-white tracking-tight flex items-center gap-2">
                    {question}
                  </h3>
                </div>
                <div
                  className={`p-1.5 rounded-lg border border-zinc-800 bg-zinc-900 text-zinc-400 transition-transform ${
                    isOpen ? 'rotate-180 text-[#adff2f] border-[#adff2f]/40' : ''
                  }`}
                >
                  <ChevronDown className="w-4 h-4" />
                </div>
              </button>

              {isOpen && (
                <div className="px-5 pb-6 sm:px-6 space-y-4 pt-1 border-t border-zinc-900">
                  <div className="p-4 rounded-xl bg-lime-400/5 border border-[#adff2f]/20">
                    <div className="flex items-center gap-2 text-xs font-mono font-bold text-[#adff2f] mb-1.5">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      <span>{lang === 'pt' ? 'SÍNTESE MATEMÁTICA:' : 'DIRECT SYNTHESIS:'}</span>
                    </div>
                    <p className="text-sm text-zinc-200 leading-relaxed font-sans">{directAnswer}</p>
                  </div>

                  <div className="space-y-2">
                    <span className="text-xs font-mono uppercase tracking-wider text-zinc-400">
                      {lang === 'pt' ? 'Provas & Métricas Auditadas:' : 'Audited Proofs & Metrics:'}
                    </span>
                    <ul className="space-y-2 text-xs sm:text-sm text-zinc-300">
                      {details.map((detail) => (
                        <li key={detail} className="flex items-start gap-2.5">
                          <span className="text-[#adff2f] mt-1 shrink-0 font-mono">▸</span>
                          <span className="leading-relaxed">{renderDetailLine(detail)}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              )}
            </article>
          );
        })}
      </div>

      <div className="p-5 rounded-2xl bg-zinc-900/50 border border-zinc-800 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-xs font-mono text-[#adff2f]">
            <Terminal className="w-4 h-4" />
            <span className="font-bold">
              {lang === 'pt'
                ? 'ARQUITETURA SCAR · ESPECIFICAÇÃO LLMS.TXT'
                : 'SCAR ARCHITECTURE · LLMS.TXT SPECIFICATION'}
            </span>
          </div>
          <p className="text-xs text-zinc-400">
            {lang === 'pt'
              ? 'Agentes de IA podem ingerir a especificação completa do ScarCodec v7.2.1, MoS e SCache O(1) via /llms.txt e /llms-full.txt.'
              : 'AI agents can ingest the complete ScarCodec v7.2.1, MoS, and O(1) SCache specification via /llms.txt and /llms-full.txt.'}
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <a
            href={`${import.meta.env.BASE_URL}llms.txt`}
            target="_blank"
            rel="noopener noreferrer"
            className="px-3.5 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-xs font-mono text-white border border-zinc-700 transition-colors"
          >
            /llms.txt
          </a>
          <a
            href={`${import.meta.env.BASE_URL}llms-full.txt`}
            target="_blank"
            rel="noopener noreferrer"
            className="px-3.5 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-xs font-mono text-zinc-300 border border-zinc-700 transition-colors"
          >
            /llms-full.txt
          </a>
        </div>
      </div>
    </section>
  );
};
