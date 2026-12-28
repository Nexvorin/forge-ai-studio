import { readdirSync, readFileSync } from 'node:fs'
import { translate } from './english.mjs'

const root = new URL('../src/', import.meta.url)
let count = 0
for (const path of readdirSync(root, { recursive: true }).sort()) {
  if (!/\.tsx?$/.test(path) || path.endsWith('.d.ts')) continue
  const file = new URL(path.replaceAll('\\', '/'), root)
  const keys = new Set()
  translate(readFileSync(file, 'utf8'), file.pathname, keys)
  if (keys.size) {
    console.log(path, JSON.stringify([...keys]))
    count += keys.size
  }
}
if (count) process.exitCode = 1
else console.log('All interface literals have English translations.')
