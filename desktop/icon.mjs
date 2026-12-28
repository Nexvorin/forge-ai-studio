// Regenerate the desktop icon from the same scalable mark used by the navigation rail.
import { readFile, writeFile } from 'node:fs/promises'
import sharp from 'sharp'

const source = await readFile(new URL('../frontend/public/forge.svg', import.meta.url))
const sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
const header = Buffer.alloc(6 + 16 * sizes.length)
header.writeUInt16LE(1, 2)
header.writeUInt16LE(sizes.length, 4)
const parts = [header]
let offset = header.length
for (const [i, size] of sizes.entries()) {
  const img = await sharp(source, { density: 192 }).resize(size, size, { fit:'contain', background:'#0000' }).png().toBuffer()
  const at = 6 + 16 * i
  header[at] = header[at + 1] = size % 256
  header.writeUInt16LE(1, at + 4)
  header.writeUInt16LE(32, at + 6)
  header.writeUInt32LE(img.length, at + 8)
  header.writeUInt32LE(offset, at + 12)
  parts.push(img)
  offset += img.length
}
await writeFile(new URL('./forge.ico', import.meta.url), Buffer.concat(parts))
await writeFile(new URL('./boot/forge.svg', import.meta.url), source)
