import fs from 'node:fs';
const manifest = JSON.parse(fs.readFileSync('dist/responsive-manifest.json', 'utf8'));
const missing = Object.values(manifest.images || {}).filter((entry) => !entry.file);
if (missing.length) process.exitCode = 1;
console.log(`responsive entries: ${Object.keys(manifest.images || {}).length}`);
