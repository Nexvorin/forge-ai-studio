// Check the private interpreter before spawning it. Pins are part of app.asar.
// Installation already verifies the full CPU inventory. Startup always rechecks
// CPython, its path configuration and the complete compiled Forge backend.
const fs = require('node:fs')
const fsp = require('node:fs/promises')
const path = require('node:path')
const { createHash, randomUUID } = require('node:crypto')

function requireValid(value) {
  if (!value) throw new Error('Runtime integrity check failed')
}

const hash = data => createHash('sha256').update(data).digest('hex')
const validDigest = value => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value)
const folded = value => process.platform === 'win32' ? value.toLowerCase() : value

async function localFolder(folder) {
  const stat = await fsp.lstat(folder)
  requireValid(stat.isDirectory() && !stat.isSymbolicLink())
  requireValid(folded(await fsp.realpath(folder)) === folded(path.resolve(folder)))
}

async function regular(file) {
  const stat = await fsp.lstat(file, { bigint: true })
  requireValid(stat.isFile() && !stat.isSymbolicLink() && stat.nlink === 1n && stat.size <= 2n ** 31n)
  return [stat.dev, stat.ino, stat.birthtimeNs, stat.ctimeNs, stat.mtimeNs, stat.size]
}

async function readJson(file, max) {
  const stamp = await regular(file)
  requireValid(stamp[5] > 0n && stamp[5] <= BigInt(max))
  const bytes = await fsp.readFile(file)
  requireValid(BigInt(bytes.length) === stamp[5])
  return JSON.parse(bytes.toString('utf8'))
}

async function fileDigest(file, size) {
  if (size <= 1024n * 1024n) return hash(await fsp.readFile(file))
  const digest = createHash('sha256')
  for await (const data of fs.createReadStream(file, { highWaterMark: 1024 * 1024 })) digest.update(data)
  return digest.digest('hex')
}

// A warm start may reuse checks only for unchanged, large CUDA DLLs. A move,
// replacement, changed timestamp, size, volume or pinned hash invalidates them.
// This is a local corruption check. It cannot authenticate a writable installation.
async function cudaCache(user) {
  const file = path.join(user, 'cuda-integrity.json')
  let previous = new Set(), writable = true
  const next = new Set()
  try {
    await localFolder(user)
    const data = await readJson(file, 64 * 1024)
    requireValid(data?.format === 'forge-cuda-1' && Array.isArray(data.checked)
      && data.checked.length <= 256 && data.checked.every(validDigest))
    previous = new Set(data.checked)
  } catch (error) {
    writable = error.code === 'ENOENT'
  }
  async function save() {
    if (!writable || (previous.size === next.size && [...next].every(item => previous.has(item)))) return
    const temp = file + '.' + randomUUID()
    await localFolder(user)
    await fsp.writeFile(temp, JSON.stringify({format:'forge-cuda-1', checked:[...next].sort()}), {flag:'wx'})
    try {
      if (previous.size) await regular(file)
      await fsp.rename(temp, file)
    } catch (error) {
      await fsp.unlink(temp).catch(() => {})
      throw error
    }
  }
  return { previous, next, save }
}

async function verifyFiles(root, expected, metrics, {cache, cpu = false} = {}) {
  const names = Object.keys(expected)
  requireValid(names.length > 0 && names.length <= 20000)
  const folders = new Set()
  for (const name of names) {
    requireValid(validDigest(expected[name]) && name.length <= 420)
    const parts = name.split('/')
    requireValid(parts.length <= 48 && parts.every(p => /^[a-z0-9_+().@ -][a-z0-9_+().@ -]*$/i.test(p)
      && !/[. ]$/.test(p) && p.length <= 200))
    for (let i=1; i<parts.length; i++) folders.add(parts.slice(0,i).join('/'))
  }
  const queue = [''], actual = []
  while (queue.length) {
    const parent = queue.pop(), folder = path.join(root, parent)
    await localFolder(folder)
    for (const item of await fsp.readdir(folder, {withFileTypes:true})) {
      const key = parent ? parent + '/' + item.name : item.name
      requireValid(!item.isSymbolicLink())
      if (cpu && key === 'Lib') {
        await localFolder(path.join(root, 'Lib'))
        await localFolder(path.join(root, 'Lib', 'site-packages'))
        continue
      }
      if (cache && key === '.installed') continue
      if (item.isDirectory()) {
        requireValid(folders.has(key))
        queue.push(key)
      } else {
        requireValid(item.isFile() && Object.hasOwn(expected, key))
        actual.push(key)
      }
    }
  }
  requireValid(actual.length === names.length)
  let index = 0
  async function check() {
    while (index < actual.length) {
      const key = actual[index++], file = path.join(root, key)
      const stamp = await regular(file), size = stamp[5]
      const large = cache && size > 8n * 1024n * 1024n && key.endsWith('.dll') && stamp[1] !== 0n
      const tag = large ? hash([folded(file), expected[key], ...stamp].join('\0')) : null
      if (tag) cache.next.add(tag)
      if (tag && cache.previous.has(tag)) {
        metrics.reused += Number(size)
        continue
      }
      requireValid(await fileDigest(file, size) === expected[key])
      requireValid((await regular(file)).join() === stamp.join())
      metrics.read += Number(size)
    }
  }
  const results = await Promise.allSettled(Array.from({length:4}, check))
  requireValid(results.every(result => result.status === 'fulfilled'))
}

function cudaFiles(data, pins) {
  requireValid(data && typeof data === 'object' && !Array.isArray(data))
  const keys = Object.keys(data).sort()
  requireValid(keys.length <= 20000)
  const code = {}
  for (const [name, digest] of Object.entries(pins.bootstrap)) {
    requireValid(data[name] === (name === 'python312._pth' ? pins.cudaPaths : digest))
  }
  for (const name of keys) {
    if (Object.hasOwn(pins.bootstrap, name)) continue
    const parts = name.split('/')
    requireValid(parts.length >= 4 && parts[0] === 'Lib' && parts[1] === 'site-packages')
    if (pins.cudaMetadata.includes(parts[2])) {
      // Wheel RECORD, package metadata and licenses cannot add executable modules.
      requireValid(parts.length === 4 || parts[3] === 'licenses')
      requireValid(/^(?:LICENSE(?:[.-][a-z0-9.-]+)?|THIRDPARTYNOTICES\.txt|RECORD|METADATA|WHEEL|top_level\.txt|entry_points\.txt)$/i.test(parts.at(-1)))
      requireValid(!/\.(?:py[cd]?|dll|exe|pth|bat|cmd)$/i.test(name))
    } else {
      code[name] = data[name]
    }
  }
  requireValid(hash(JSON.stringify(code)) === pins.cuda)
  return data
}

async function chooseRuntime(resources, pins, user) {
  const cpu = path.join(resources, 'runtime')
  const gpu = path.join(resources, 'runtime-cuda')
  const metrics = {read:0, reused:0}
  await localFolder(resources)
  await verifyFiles(cpu, pins.bootstrap, metrics, {cpu:true})
  await verifyFiles(path.join(resources, 'studio', 'forge'), pins.backend, metrics)
  const fallback = {python:path.join(cpu, 'python.exe'), cuda:false, warning:false, metrics}
  try {
    await fsp.lstat(gpu)
  } catch (error) {
    return {...fallback, warning:error.code !== 'ENOENT'}
  }
  try {
    await localFolder(gpu)
    const installed = await readJson(path.join(gpu, '.installed'), 4 * 1024 * 1024)
    const checked = cudaFiles(installed, pins)
    const cache = await cudaCache(user)
    await verifyFiles(gpu, checked, metrics, {cache})
    await cache.save().catch(() => {})
    return {python:path.join(gpu, 'python.exe'), cpu:fallback.python, cuda:true, warning:false, metrics}
  } catch {
    return {...fallback, warning:true}
  }
}

module.exports = { chooseRuntime }
