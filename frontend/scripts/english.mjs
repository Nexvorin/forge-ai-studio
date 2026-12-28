import ts from 'typescript-api'
import { existsSync, readFileSync } from 'node:fs'

const dictionary = path => {
  const url = new URL(path, import.meta.url)
  return existsSync(url) ? JSON.parse(readFileSync(url, 'utf8')) : {}
}
const core = { ...dictionary('../en.json'), ...dictionary('../src/reforge/en.json'),
  ...dictionary('../src/reforge/hardware.en.json'), ...dictionary('../src/reforge/advanced.en.json') }
const modules = ['vision', 'imaging'].map(name => [name, {
  ...dictionary('../src/' + name + '/en.json'),
  ...(name==='imaging' && {
    ...dictionary('../src/imaging/captions.en.json'),
    ...dictionary('../src/imaging/encoders.en.json'),
    ...dictionary('../src/imaging/stream.en.json'),
  }),
}])

// Only literals proven to be UI source at build time are bilingual. Never inspect DOM text,
// model responses, user fields, file contents, or the data passed across the API.
export function translate(code, name, missing = null) {
  const id = name.replaceAll('\\', '/')
  const words = { ...core, ...modules.find(([key]) => id.includes('/src/' + key + '/'))?.[1] }
  const file = ts.createSourceFile(id, code, ts.ScriptTarget.Latest, true)
  const edits = []
  const tables = new Set()
  function visit(n) {
    const jsx = ts.isJsxText(n)
    const template = ts.isTemplateLiteralToken(n) && !ts.isNoSubstitutionTemplateLiteral(n)
    if ((jsx || ts.isStringLiteralLike(n) || template) && /[а-яё]/i.test(n.text) && !ts.isLiteralTypeNode(n.parent)) {
      const key = n.text.trim().replace(/\s+/g, ' ')
      if (!Object.hasOwn(words, key) || !words[key]) {
        if (missing) missing.add(key)
        else throw Error('Missing English translation in ' + id + ' — ' + key)
        return
      }
      const copy = id.endsWith('/Teachers.tsx') && key === 'Русский язык' ? 'Russian language'
        : id.endsWith('/runs.tsx') && key === 'Ошибка' ? 'Loss'
        : id.endsWith('/Hardware.tsx') && key === 'Загрузка' ? 'Load'
        : id.includes('/distill/') && key === 'Проверка' ? 'Review' : words[key]
      const wrap = phrase => JSON.stringify(n.text.match(/^\s*/)[0] + phrase + n.text.match(/\s*$/)[0])
      const ru = jsx ? wrap(key) : JSON.stringify(n.text)
      const en = wrap(copy)
      let start = jsx ? n.getFullStart() : n.getStart(file)
      let end = n.getEnd()
      let text = '(globalThis.document.documentElement.lang==="en"?' + en + ':' + ru + ')'
      if (jsx || ts.isJsxAttribute(n.parent)) {
        text = '{' + text + '}'
      } else if (template) {
        start++
        end -= ts.isTemplateHead(n) || ts.isTemplateMiddle(n) ? 2 : 1
        text = '$' + '{' + text + '}'
      } else if (ts.isPropertyAssignment(n.parent) && n.parent.name === n) {
        text = '[' + text + ']'
      }
      edits.push({start, end, text})
      // Top-level tables of display labels (routes, tab titles, hints) are live bindings.
      // Recompute only those pure initializers. Interactive components never remount.
      for (let p = n.parent; p && !ts.isFunctionLike(p); p = p.parent) {
        if (ts.isVariableDeclaration(p) && ts.isVariableDeclarationList(p.parent)
            && ts.isVariableStatement(p.parent.parent) && ts.isSourceFile(p.parent.parent.parent)) {
          tables.add(p)
        }
      }
    }
    ts.forEachChild(n, visit)
  }
  visit(file)
  if (missing || !edits.length) return code
  function patch(source, start, end, changes) {
    let str = source.slice(start, end)
    for (const edit of changes.toReversed()) {
      if (edit.start >= start && edit.end <= end)
        str = str.slice(0, edit.start - start) + edit.text + str.slice(edit.end - start)
    }
    return str
  }
  const refresh = []
  const replaced = new Set()
  for (const decl of tables) {
    if (!ts.isIdentifier(decl.name) || !decl.initializer) throw Error('Unsupported translation table in ' + id)
    const at = decl.parent.getStart(file)
    if (!replaced.has(at) && code.slice(at, at + 5) === 'const') {
      edits.push({start: at, end: at + 5, text: 'let'})
      replaced.add(at)
    }
    const init = patch(code, decl.initializer.getStart(file), decl.initializer.getEnd(), edits)
    refresh.push(decl.name.getText(file) + '=' + init)
  }
  edits.sort((a, b) => a.start - b.start)
  const subscription = refresh.length
    ? '\n;globalThis.addEventListener("forge-language",()=>{' + refresh.join(';\n') + '});\n'
    : ''
  return patch(code, 0, code.length, edits) + subscription
}

export default function english(initialEnglish) {
  return {
    name: 'forge-bilingual',
    enforce: 'pre',
    transformIndexHtml: html => initialEnglish ? html.replace('lang="ru"', 'lang="en"') : html,
    transform(code, id) {
      if (!/\/src\/.*\.tsx?$/.test(id.replaceAll('\\','/')) || id.includes('node_modules')) return
      return translate(code, id)
    },
  }
}
