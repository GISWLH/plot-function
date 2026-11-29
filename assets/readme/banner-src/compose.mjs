// Compose the README banner SVG on plain white, bottom to top: faded cartoon props,
// the 3D globe render, the plot-function wordmark (outlined Inter) and one line of code
// (outlined JetBrains Mono) -- outlined glyphs mean no web fonts are needed.
//
// usage: node compose.mjs <globe-image> <props-image | -> <out.svg> [layout-json]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import opentype from 'opentype.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const [globeImage, propsImage, outSvg, layoutJson] = process.argv.slice(2);
const L = {
  W: 1600, H: 500,
  titleSize: 112, titleY: 250,             // wordmark baseline
  size: 31, codeX: 150, baseline: 328,     // code line
  chip: false,                             // GitHub-style code background
  sceneX: 905, sceneY: 0, sceneW: 720, sceneH: 500,
  ...(layoutJson ? JSON.parse(layoutJson) : {}),
};
const load = (pkg, file) => {
  const buf = fs.readFileSync(path.join(here, 'node_modules', '@fontsource', pkg, 'files', file));
  return opentype.parse(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
};
const medium = load('jetbrains-mono', 'jetbrains-mono-latin-500-normal.woff');
const bold = load('jetbrains-mono', 'jetbrains-mono-latin-700-normal.woff');
const inter = load('inter', 'inter-latin-800-normal.woff');

// Neutral, GitHub-light-like syntax colours.
const ink = { prompt: '#b6bec9', fn: '#1f2328', punct: '#6e7781', str: '#0a3069' };
const runs = [
  [medium, '>>> ', ink.prompt],
  [bold, 'plot_map', ink.fn],
  [medium, '(', ink.punct],
  [medium, '"era5.nc"', ink.str],
  [medium, ', ', ink.punct],
  [medium, '"t2m"', ink.str],
  [medium, ')', ink.punct],
];
const r2 = (v) => Math.round(v * 100) / 100;
const adv = (f, t) => f.getAdvanceWidth(t, L.size, { kerning: true });
let x = L.codeX;
const paths = [];
for (const [f, text, fill] of runs) {
  paths.push(`<path fill="${fill}" d="${f.getPath(text, x, L.baseline, L.size, { kerning: true }).toPathData(2)}"/>`);
  x += adv(f, text);
}
const codeW = x - L.codeX;

// wordmark, optically aligned with the code's left edge
const tOpts = { kerning: true, letterSpacing: -0.035 };
const title = inter.getPath('plot-function', L.codeX - L.titleSize * 0.045, L.titleY, L.titleSize, tOpts);
const titleW = inter.getAdvanceWidth('plot-function', L.titleSize, tOpts);

const padX = L.size * 0.62, chipH = L.size * 1.9;
const chip = L.chip
  ? `<rect x="${r2(L.codeX - padX)}" y="${r2(L.baseline - L.size * 0.37 - chipH / 2)}" width="${r2(codeW + 2 * padX)}" height="${r2(chipH)}" rx="${r2(L.size * 0.3)}" fill="#f6f8fa" stroke="#d1d9e0" stroke-width="1.2"/>`
  : '';

const dataUri = (file) => `data:${file.endsWith('.webp') ? 'image/webp' : 'image/png'};base64,${fs.readFileSync(file).toString('base64')}`;
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${L.W}" height="${L.H}" viewBox="0 0 ${L.W} ${L.H}" role="img" aria-labelledby="t d">
<title id="t">plot-function</title>
<desc id="d">plot-function: plot_map("era5.nc", "t2m"), next to a 3D globe of the July minus January 2 m temperature contrast, with faded cartoon charts around it.</desc>
<rect width="${L.W}" height="${L.H}" fill="#ffffff"/>
${propsImage && propsImage !== '-' ? `<image x="0" y="0" width="${L.W}" height="${L.H}" href="${dataUri(propsImage)}"/>` : ''}
<image x="${L.sceneX}" y="${L.sceneY}" width="${L.sceneW}" height="${L.sceneH}" href="${dataUri(globeImage)}"/>
<path fill="#1f2328" d="${title.toPathData(2)}"/>
${chip}
${paths.join('\n')}
</svg>
`;
fs.writeFileSync(outSvg, svg);
console.log(`wrote ${outSvg} (${(svg.length / 1024).toFixed(0)} KiB); title to ${r2(L.codeX + titleW)} px, code to ${r2(L.codeX + codeW)} px`);
