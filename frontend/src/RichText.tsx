import { memo, type ReactNode } from 'react'
import Markdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import { createLowlight, common } from 'lowlight'
import { CopyButton } from './ui'
import 'katex/dist/katex.min.css'
import './richtext.css'

const syntax = createLowlight(common)
type Tokens = ReturnType<typeof syntax.highlight>['children']
function syntaxNodes(nodes: Tokens): ReactNode {
  return nodes.map((node,index) => {
    if (node.type === 'text') return node.value
    if (node.type !== 'element' || node.tagName !== 'span') return null
    const names = node.properties.className
    return <span key={index} className={Array.isArray(names) ? names.join(' ') : undefined}>{syntaxNodes(node.children)}</span>
  })
}

const components: Components = {
  h1: ({children}) => <h3>{children}</h3>,
  h2: ({children}) => <h3>{children}</h3>,
  img: ({alt}) => <span className="muted">[Изображение{alt && ' · ' + alt}]</span>,
  a: ({href,children}) => <span className="inline-link">{children}{href && !href.startsWith('#') && <CopyButton text={href} label="Скопировать ссылку"/>}</span>,
  table: ({children}) => <div className="table-wrap"><table>{children}</table></div>,
  pre: ({children,node}) => {
    const code = node?.children[0]
    if (code?.type !== 'element' || code.tagName !== 'code' || code.children[0]?.type !== 'text') return <pre>{children}</pre>
    const names = code.properties.className
    const language = Array.isArray(names) ? String(names[0] || '').replace(/^language-/,'') : ''
    const source = code.children[0].value.replace(/\n$/,'')
    let body: ReactNode = source
    if (language && syntax.registered(language) && source.length <= 20000) {
      try { body = syntaxNodes(syntax.highlight(language,source).children) }
      catch { body = source }
    }
    return <div className="code-example">
      <div className="split"><span className="small muted">{language || 'Код'}</span><CopyButton text={source} label="Копировать код"/></div>
      <pre><code>{body}</code></pre>
    </div>
  },
}

export default memo(function RichText({ text }: { text: string }) {
  if (text.length > 100000) return <div style={{ whiteSpace:'pre-wrap' }}>{text}</div>
  return <div className="rich-text"><Markdown components={components}
    remarkPlugins={[remarkGfm, remarkMath]}
    rehypePlugins={[[rehypeKatex, { trust:false, maxExpand:500, maxSize:20, strict:'ignore' }]]}>
    {text}
  </Markdown></div>
})
