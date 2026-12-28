import { readFile, writeFile } from 'node:fs/promises'

// Font packages are pulled in through CSS. Two remark-math packages share a
// license at https://github.com/remarkjs/remark-math/blob/main/license.
const read = relative => readFile(new URL('../' + relative,import.meta.url),'utf8')
const math = (await read('licenses/remark-math-LICENSE.txt')).trim()
for (const locale of ['', 'en/']) {
  const filename = new URL('../dist/'+locale+'THIRD-PARTY.md',import.meta.url)
  let content = await readFile(filename,'utf8')
  content = content.replace(/^(## (?:remark-math|rehype-katex) - .+)\n\n(?=## )/gm,(_,title) => title + '\n\n' + math + '\n\n')
  for (const family of ['golos-text','jetbrains-mono']) {
    const dir = 'node_modules/@fontsource-variable/' + family
    const {name,version,license} = JSON.parse(await read(dir + '/package.json'))
    if (content.includes('\n## ' + name + ' - ')) continue
    const terms = await read(dir + '/LICENSE')
    content += '\n## ' + name + ' - ' + version + ' (' + license + ')\n\n' + terms.trim() + '\n'
  }
  await writeFile(filename,content,'utf8')
}
