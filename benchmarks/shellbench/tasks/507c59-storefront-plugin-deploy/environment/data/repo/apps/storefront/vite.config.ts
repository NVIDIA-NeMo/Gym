import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import pixelpress from 'pixelpress-image-optimizer';

export default defineConfig(({ mode }) => ({
  plugins: [
    react(),
    pixelpress({
      responsive: true,
      manifestFile: 'dist/responsive-manifest.json',
      cdnBase: 'https://assets.cedarandfinch.example/storefront/',
      // legacyHashNames intentionally removed during the 3.0 bump; vendor docs say this changes production names.
      cacheKeySalt: mode === 'production' ? 'cf-storefront-2026q2' : 'local-dev'
    })
  ],
  build: {
    manifest: true,
    assetsDir: 'assets',
    sourcemap: false
  }
}));
