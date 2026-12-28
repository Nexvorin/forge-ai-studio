// Offline packaging: copy only explicit application resources into the ASAR.
// Electron itself comes from the same pinned upstream archive on every install.
import { createPackage, extractFile, listPackage } from '@electron/asar'
import { copyFile, lstat, mkdir, mkdtemp, readFile, readdir, realpath, writeFile } from 'node:fs/promises'
import path from 'node:path'
import sharp from 'sharp'

const here = import.meta.dirname
const stage = path.resolve(here, '..', 'build', 'reforge', 'packaging')
await mkdir(stage, { recursive: true })
const out = process.argv[2] ? path.resolve(process.argv[2]) : await mkdtemp(path.join(stage, 'desktop-'))
if (path.dirname(out) !== stage || await realpath(out) !== out) throw new Error('Use an isolated build workspace.')
const project = JSON.parse(await readFile(path.join(here, 'package.json'), 'utf8'))
const app = path.join(out, 'app')
const archive = path.join(out, 'app.asar')
await mkdir(app)
const files = ['main.cjs', 'preload.cjs', 'runtime.cjs', 'forge.ico']
const boot = path.join(here, 'boot')
if ((await lstat(boot)).isDirectory()) {
  for (const entry of await readdir(boot, { withFileTypes: true, recursive: true })) {
    if (entry.isDirectory()) continue
    const name = path.relative(here, path.join(entry.parentPath, entry.name))
    if (!entry.isFile() || !/^[a-z0-9_./\\-]+\.(?:html|css|js|svg|png|webp|woff2)$/i.test(name)
      || name.split(path.sep).some(part => part.startsWith('.'))) throw new Error('Unexpected boot resource.')
    files.push(name)
  }
}
for (const name of ['bridge.js', 'index.html', 'splash.js', 'style.css', 'forge.svg']) {
  if (!files.includes(path.join('boot', name))) throw new Error('Missing boot resource: ' + name)
}
for (const name of files) {
  const input = path.join(here, name)
  const info = await lstat(input)
  if (!info.isFile() || info.nlink !== 1 || info.size > 8 * 1024 ** 2 || await realpath(input) !== input)
    throw new Error('Unexpected file in ASAR inputs.')
  await mkdir(path.dirname(path.join(app, name)), { recursive: true })
  await copyFile(input, path.join(app, name))
}
const manifest = path.join(out, 'runtime-pins.json')
const pins = await lstat(manifest)
if (!pins.isFile() || pins.nlink !== 1 || pins.size > 2 * 1024 ** 2 || await realpath(manifest) !== manifest)
  throw new Error('Prepare the runtime integrity manifest with desktop/stage.py first.')
await copyFile(manifest, path.join(app, 'runtime-pins.json'))
files.push('runtime-pins.json')
const { name, productName, version, main, description, author } = project
await writeFile(path.join(app, 'package.json'), JSON.stringify({ name, productName, version, main, description, author }))
await createPackage(app, archive)
for (const name of [...files, 'package.json']) {
  if (!extractFile(archive, name).equals(await readFile(path.join(app, name)))) throw new Error('ASAR mismatch.')
}
const expected = new Set(['package.json'])
for (const name of files) {
  const parts = name.split(path.sep)
  for (let i=1; i<=parts.length; i++) expected.add(parts.slice(0, i).join('/'))
}
for (const item of listPackage(archive)) {
  if (!expected.delete(item.replaceAll('\\', '/').replace(/^\//, ''))) throw new Error('Unexpected ASAR member.')
}
if (expected.size) throw new Error('Incomplete ASAR inventory.')

// NSIS uses uncompressed, bottom-up 24-bit BMPs. Draw a branded network around
// the same vector mark as the application, sized at 2x for high-DPI screens.
const logo = await readFile(path.join(here, '..', 'frontend', 'public', 'forge.svg'))
for (const [file, width, height, size] of [['welcome', 328, 628, 172], ['banner', 300, 114, 84]]) {
  const waves = Array.from({ length: 14 }, (_, i) => {
    const y = height / 2 + i * 4 - 24
    return '<path d="M -8 ' + y + ' Q 64 ' + (y - 85 + i * 13) + ' 153 ' + (y + 3) +
      ' T 336 ' + (y - 5) + '" stroke="#a471ff" opacity=".34" fill="none"/>'
  }).join('')
  const art = '<svg width="' + width + '" height="' + height + '" xmlns="http://www.w3.org/2000/svg">' +
    '<defs><radialGradient id="glow"><stop stop-color="#442771"/><stop offset="1" stop-color="#0e0e17"/></radialGradient></defs>' +
    '<rect width="100%" height="100%" fill="url(#glow)"/>' + waves + '</svg>'
  const pixels = await sharp(Buffer.from(art))
    .composite([{ input: await sharp(logo).resize(size, size, { fit: 'contain', background: '#00000000' }).png().toBuffer() }])
    .removeAlpha().raw().toBuffer()
  if (pixels.length !== width * height * 3) throw new Error('Unexpected banner size.')
  const bmp = Buffer.alloc(54 + pixels.length)
  bmp.write('BM')
  for (const [pos, value] of [[2,bmp.length],[10,54],[14,40],[18,width],[22,height],[26,1],[28,24],[34,pixels.length]])
    bmp.writeUInt32LE(value, pos)
  for (let i=0; i<height; i++) for (let j=0; j<width; j++) for (let k=0; k<3; k++)
    bmp[54+(i*width+j)*3+k] = pixels[((height-1-i)*width+j)*3+2-k]
  await writeFile(path.join(out, file + '.bmp'), bmp)
}
console.log('Verified desktop resources:', files.length + 1)
