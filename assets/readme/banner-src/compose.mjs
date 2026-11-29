// Compose the README banner SVG: one line of code (outlined JetBrains Mono, so no web
// fonts are needed) centred over the cartoon 3D render, on plain white.
//
// usage: node compose.mjs <scene-image> <out.svg>
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import opentype from 'opentype.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const [sceneImage, outSvg] = process.argv.slice(2);
const load = (file) => {
  const buf = fs.readFileSync(path.join(here, 'node_modules', '@fontsource', 'jetbrains-mono', 'files', file));
  return opentype.parse(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
};
const bold = load('jetbrains-mono-latin-800-normal.woff');
const regular = load('jetbrains-mono-latin-700-normal.woff');

const W = 1600, H = 540;
const SIZE = 50, BASELINE = 287;
const ink = { prompt: '#c3c8e0', fn: '#4b47e8', punct: '#8a90b4', str: '#ff5a6e', cursor: '#ffc23d' };
const runs = [
  [regular, '>>> ', ink.prompt],
  [bold, 'plot_map', ink.fn],
  [regular, '(', ink.punct],
  [bold, '"era5.nc"', ink.str],
  [regular, ', ', ink.punct],
  [bold, '"t2m"', ink.str],
  [regular, ')', ink.punct],
];
const r2 = (v) => Math.round(v * 100) / 100;
const widthOf = (f, t) => f.getAdvanceWidth(t, SIZE, { kerning: true });
const cursorW = SIZE * 0.56, cursorGap = SIZE * 0.14;
const total = runs.reduce((s, [f, t]) => s + widthOf(f, t), 0) + cursorGap + cursorW;
let x = (W - total) / 2;
const paths = [];
for (const [f, text, fill] of runs) {
  const p = f.getPath(text, x, BASELINE, SIZE, { kerning: true });
  paths.push(`<path fill="${fill}" d="${p.toPathData(2)}"/>`);
  x += widthOf(f, text);
}
const capH = SIZE * 0.73;
const cursor = `<rect x="${r2(x + cursorGap)}" y="${r2(BASELINE - capH)}" width="${r2(cursorW)}" height="${r2(capH + SIZE * 0.08)}" rx="${r2(SIZE * 0.1)}" fill="${ink.cursor}"/>`;

const img = fs.readFileSync(sceneImage);
const mime = sceneImage.endsWith('.webp') ? 'image/webp' : 'image/png';
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="t d">
<title id="t">plot-function</title>
<desc id="d">plot_map("era5.nc", "t2m") surrounded by cartoon 3D props: a planet with a map pin, a terraced contour island, a bar chart, a donut chart, a line chart, a cloud and confetti.</desc>
<rect width="${W}" height="${H}" fill="#ffffff"/>
<image x="0" y="0" width="${W}" height="${H}" href="data:${mime};base64,${img.toString('base64')}"/>
${paths.join('\n')}
${cursor}
</svg>
`;
fs.writeFileSync(outSvg, svg);
console.log(`wrote ${outSvg} (${(svg.length / 1024).toFixed(0)} KiB); code line ${r2((W - total) / 2)}–${r2((W + total) / 2)} px`);
