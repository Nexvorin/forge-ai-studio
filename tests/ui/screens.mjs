// Generate real RU and EN screenshots for review in a disposable profile.
process.argv.push('--shots')
await import('./studio.mjs')
