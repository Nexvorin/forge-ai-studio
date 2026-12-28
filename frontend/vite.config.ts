import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

import english from './scripts/english.mjs'

export default defineConfig(({ mode }) => ({
  plugins: [english(mode === 'english'), react()],
  base: './',
  build: {
    assetsInlineLimit: 0,
    license: { fileName: 'THIRD-PARTY.md' },
    rolldownOptions: {
      output: {
        codeSplitting: { groups: [
          { name: 'math', test: /[\\/]node_modules[\\/]katex[\\/]/ },
          { name: 'syntax', test: /[\\/]node_modules[\\/](?:lowlight|highlight\.js)[\\/]/ },
        ] },
      },
    },
  },
}))
