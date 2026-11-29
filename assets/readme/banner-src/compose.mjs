// Compose the README banner SVG: vector typography (converted to outlines, so the
// SVG renders identically everywhere without web fonts) + the 3D render.
//
// usage: node compose.mjs <scene-image> <out.svg>
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import opentype from 'opentype.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const [sceneImage, outSvg] = process.argv.slice(2);
const font = (pkg, file) => {
  const buf = fs.readFileSync(path.join(here, 'node_modules', '@fontsource', pkg, 'files', file));
  return opentype.parse(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
};
const F = {
  black: font('inter', 'inter-latin-800-normal.woff'),
  semi: font('inter', 'inter-latin-600-normal.woff'),
  medium: font('inter', 'inter-latin-500-normal.woff'),
  mono: font('jetbrains-mono', 'jetbrains-mono-latin-500-normal.woff'),
  monoBold: font('jetbrains-mono', 'jetbrains-mono-latin-600-normal.woff'),
};

const r2 = (v) => Math.round(v * 100) / 100;
/** Outline a run of text; returns {d, width}. letterSpacing is in em. */
function outline(f, text, x, y, size, letterSpacing = 0) {
  const opts = { kerning: true, letterSpacing };
  const p = f.getPath(text, x, y, size, opts);
  p.commands.forEach((c) => { for (const k of ['x', 'y', 'x1', 'y1', 'x2', 'y2']) if (k in c) c[k] = r2(c[k]); });
  const width = f.getAdvanceWidth(text, size, opts) - letterSpacing * size;
  return { d: p.toPathData(2), width };
}
/** Several differently styled runs on one baseline. */
function runs(list, x, y) {
  let cx = x;
  const out = [];
  for (const { f, text, size, fill, ls = 0 } of list) {
    const o = outline(f, text, cx, y, size, ls);
    out.push(`<path fill="${fill}" d="${o.d}"/>`);
    cx += o.width + ls * size;
  }
  return { svg: out.join(''), width: cx - x };
}

const W = 1600, H = 500;
const X0 = 92;
const C = {
  ink: '#0b1220', body: '#475569', muted: '#64748b', faint: '#94a3b8',
  line: '#e6ebf1', chip: '#f8fafc', blue: '#1d4ed8', red: '#b91c1c',
};
const ramp = ['#3d5ba7', '#7fb6d6', '#d6eef5', '#fff2ac', '#fdad60', '#e24731', '#c21c27'];

// -- eyebrow: a tiny discrete colour bar with triangle ends + stack names
const DY = -12;
const eyY = 150 + DY, sq = 13.5, gap = 2.5;
let ex = X0;
const eyebrow = [];
eyebrow.push(`<path fill="${ramp[0]}" d="M${ex} ${eyY - 5.5 - sq / 2 + sq / 2}l${sq * 0.8} ${-sq / 2}v${sq}z"/>`);
ex += sq * 0.8 + gap;
ramp.slice(1, -1).forEach((c) => {
  eyebrow.push(`<rect x="${r2(ex)}" y="${eyY - 5.5 - sq / 2}" width="${sq}" height="${sq}" rx="2" fill="${c}"/>`);
  ex += sq + gap;
});
eyebrow.push(`<path fill="${ramp.at(-1)}" d="M${r2(ex)} ${eyY - 5.5 - sq / 2}v${sq}l${sq * 0.8} ${-sq / 2}z"/>`);
ex += sq * 0.8 + 16;
const eyText = outline(F.semi, 'XARRAY  ·  CARTOPY  ·  MATPLOTLIB', ex, eyY, 15.5, 0.15);
eyebrow.push(`<path fill="${C.muted}" d="${eyText.d}"/>`);

// -- wordmark
const title = outline(F.black, 'plot-function', X0 - 4, 238 + DY, 94, -0.035);

// -- tagline
const tag1 = outline(F.medium, 'Journal-grade maps from NetCDF,', X0, 291 + DY, 26.5, -0.01);
const tag2 = outline(F.medium, 'in a few lines of Python.', X0, 327 + DY, 26.5, -0.01);

// -- code chip
const codeY = 390 + DY, codeSize = 20, padX = 20, chipH = 52;
const code = runs([
  { f: F.mono, text: '>>> ', size: codeSize, fill: C.faint },
  { f: F.monoBold, text: 'plot_map', size: codeSize, fill: C.blue },
  { f: F.mono, text: '(', size: codeSize, fill: C.muted },
  { f: F.mono, text: '"era5.nc"', size: codeSize, fill: C.red },
  { f: F.mono, text: ', ', size: codeSize, fill: C.muted },
  { f: F.mono, text: '"t2m"', size: codeSize, fill: C.red },
  { f: F.mono, text: ')', size: codeSize, fill: C.muted },
], X0 + padX, codeY);
const chipW = code.width + padX * 2;
const chipTop = codeY - chipH / 2 - 6.5;

const img = fs.readFileSync(sceneImage);
const mime = sceneImage.endsWith('.webp') ? 'image/webp' : sceneImage.endsWith('.jpg') ? 'image/jpeg' : 'image/png';
const SX = 585, SW = 1040;

const svg = `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-labelledby="t d">
<title id="t">plot-function</title>
<desc id="d">Journal-grade maps from NetCDF, in a few lines of Python. A 3D illustration of monthly ERA5 temperature slices, a globe of the July minus January contrast, a printed journal figure and a discrete colour bar with triangle ends.</desc>
<defs>
  <clipPath id="card"><rect width="${W}" height="${H}" rx="28"/></clipPath>
  <pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="11" cy="11" r="1.15" fill="#cbd5e1"/></pattern>
  <radialGradient id="fade" cx="${(SX + SW * 0.5) / W}" cy="0.46" r="0.42" gradientTransform="translate(${(SX + SW * 0.5) / W} 0.46) scale(1 ${W / H}) translate(${-(SX + SW * 0.5) / W} -0.46)">
    <stop offset="0" stop-color="#fff" stop-opacity="0.85"/>
    <stop offset="0.6" stop-color="#fff" stop-opacity="0.35"/>
    <stop offset="1" stop-color="#fff" stop-opacity="0"/>
  </radialGradient>
  <mask id="dotmask"><rect width="${W}" height="${H}" fill="url(#fade)"/></mask>
</defs>
<g clip-path="url(#card)">
  <rect width="${W}" height="${H}" fill="#ffffff"/>
  <rect width="${W}" height="${H}" fill="url(#dots)" mask="url(#dotmask)" opacity="0.55"/>
  <image x="${SX}" y="0" width="${SW}" height="${H}" preserveAspectRatio="xMidYMid meet" href="data:${mime};base64,${img.toString('base64')}"/>
  <g>${eyebrow.join('')}</g>
  <path fill="${C.ink}" d="${title.d}"/>
  <path fill="${C.body}" d="${tag1.d}"/>
  <path fill="${C.body}" d="${tag2.d}"/>
  <rect x="${X0}" y="${r2(chipTop)}" width="${r2(chipW)}" height="${chipH}" rx="12" fill="${C.chip}" stroke="${C.line}" stroke-width="1.2"/>
  ${code.svg}
</g>
<rect x="0.75" y="0.75" width="${W - 1.5}" height="${H - 1.5}" rx="27.5" fill="none" stroke="${C.line}" stroke-width="1.5"/>
</svg>
`;
fs.writeFileSync(outSvg, svg);
console.log(`wrote ${outSvg} (${(svg.length / 1024).toFixed(0)} KiB); title width ${title.width.toFixed(0)}px, tagline ${tag1.width.toFixed(0)}px, chip ${chipW.toFixed(0)}px`);
