import fs from 'fs';
import path from 'path';

const portfolioRoot = path.resolve(import.meta.dirname, '..');
const scarCacheRoot = path.resolve(portfolioRoot, '../scar-cache');

const srcHtml = path.join(scarCacheRoot, 'docs', 'scar_consolidado_e_roadmap.html');
const dstDir = path.join(portfolioRoot, 'public', 'painel');
const dstHtml = path.join(dstDir, 'index.html');

const srcFigsDir = path.join(
  scarCacheRoot,
  'paper_latex',
  'paper1_scientific_scarcodec',
  'reproducibility',
  'out',
  'fig_previews',
);
const dstFigsDir = path.join(dstDir, 'figures');

const figures = [
  'fig1_architecture_pareto.png',
  'fig2_real_observatory_maps.png',
  'fig3_waveforms_stalta_ligo.png',
  'fig4_systems_gpu_scache_tradeoffs.png',
];

if (!fs.existsSync(srcHtml)) {
  console.error(`[sync_painel] Missing source HTML: ${srcHtml}`);
  process.exit(1);
}

fs.mkdirSync(dstFigsDir, { recursive: true });
fs.copyFileSync(srcHtml, dstHtml);
console.log(`[sync_painel] Synced ${dstHtml} (${fs.statSync(dstHtml).size} bytes)`);

let copiedFigs = 0;
for (const fig of figures) {
  const src = path.join(srcFigsDir, fig);
  const dst = path.join(dstFigsDir, fig);
  if (fs.existsSync(src)) {
    fs.copyFileSync(src, dst);
    copiedFigs += 1;
    console.log(`[sync_painel] Synced figure ${fig} (${fs.statSync(dst).size} bytes)`);
  } else {
    console.warn(`[sync_painel] Optional preview not found: ${src}`);
  }
}

console.log(`[sync_painel] Done (1 HTML + ${copiedFigs}/${figures.length} figures).`);
