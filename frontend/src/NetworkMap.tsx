import { useRef, useState } from 'react'
import { ArrowRight, ChevronLeft, ChevronRight, Maximize2, Minus, Plus } from 'lucide-react'
import { bytes, num, type Dict } from './studio'
import { Button, Readings } from './ui'
import './network.css'

function Operator({ index }: { index:number }) {
  const points = [0,1,2,3,4]
  const labels = ['','[ tᵢ ]','','','','','','μ  σ','','zᵢ','Σ pᵢ','t₊₁']
  return <svg className="operator" viewBox="0 0 48 28" fill="none" stroke="currentColor" strokeWidth="1.4"
    strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    {index === 0 && <path d="M8 5H40M8 11H31M8 17H38M8 23H25"/>}
    {[2,4].includes(index) && points.map(i => points.map(j =>
      <rect x={9+j*6.6} y={1+i*5.5} width="4.5" height="4" rx=".6" key={i*5+j} stroke="none" fill="currentColor"
        opacity={index === 4 ? (i >= j ? 1 : .15) : (j + 1) * .18}/>))}
    {index === 3 && <>
      <ellipse cx="24" cy="14" rx="17" ry="11" opacity=".48"/>
      <path d="M24 14L12 5M24 14L40 12M25 4C32 4 35 5 39 9M34 9H39V4"/>
      <circle cx={24} cy={14} r={2} fill="currentColor"/>
    </>}
    {index === 5 && <>
      <path d="M3 17H12M21 17H29M42 17H46M7 17V5H36V10"/>
      <rect x="12" y="13" width="9" height="8" rx="1"/>
      <circle cx="36" cy="17" r="6.5"/><path d="M33 17H39M36 14V20"/>
    </>}
    {index === 6 && <>
      {points.map(i => <path key={i} d={'M7 8L24 '+(2+i*6)+'L41 20 M7 20L24 '+(2+i*6)+'L41 8'} strokeWidth=".6" opacity=".65"/>)}
      {points.map(i => <circle key={i} cx="24" cy={2+i*6} r="1.7" fill="currentColor" stroke="none"/>)}
      {[7,41].map(x => [8,20].map(y => <circle cx={x} cy={y} r="2.2" fill="currentColor" stroke="none" key={x+'-'+y}/>))}
    </>}
    {index === 8 && <path d="M8 3H16V25H8ZM16 6L39 3V25L16 22M23 6V22M31 5V24M39 10H42M39 17H42"/>}
    {labels[index] && <text x={24} y={19} fill="currentColor" stroke="none" textAnchor="middle" fontSize={15}>{labels[index]}</text>}
  </svg>
}

export default function NetworkMap({ plan }: { plan: Dict }) {
  const [selection, choose] = useState(2)
  const viewport = useRef<HTMLDivElement>(null)
  const [scale, setScale] = useState(1)
  const drag = useRef<{ start: number, from: number } | null>(null)
  const c = plan.config
  const t = plan.train
  const parts = plan.breakdown
  const length = plan.sequence_length || t.sequence_length || c.context
  const input = '[' + t.batch_size + ', ' + length + ']'
  const internal = '[' + t.batch_size + ', ' + length + ', ' + c.width + ']'
  const logits = '[' + t.batch_size + ', ' + length + ', ' + c.vocab_size + ']'
  const activation = c.activation === 'swiglu' ? 'SwiGLU' : c.activation === 'geglu' ? 'GeGLU' : 'GELU'
  const attn = c.kv_heads === c.heads ? 'MHA' : c.kv_heads === 1 ? 'MQA' : 'GQA'
  const blocks = num(c.layers)
  const norm = c.norm === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'
  type Node = [string, string, string, string, number, string, string]
  const nodes: Node[] = [
    ['Текст', 'Вход', 'Текст', 'Текст', 0, 's', 'Исходный текст разбивается на фрагменты с помощью закреплённого токенизатора.'],
    ['Токены', num(c.vocab_size) + ' в словаре', 'Текст', input, 0, 'ids = encode(s)', 'Модель получает номера фрагментов. Во время обучения из них собираются окна заданной длины.'],
    ['Векторы', num(c.width) + ' признаков', input, internal, parts.embedding, 'x = E[ids]', 'Каждому токену соответствует обучаемая строка матрицы.'],
    ['Позиция', c.position === 'rope' ? 'RoPE' : 'Обучаемая', internal, internal, parts.position,
      c.position === 'rope' ? 'Qₜ, Kₜ ← Rₜ Qₜ, Rₜ Kₜ' : 'xₜ ← xₜ + Pₜ',
      c.position === 'rope' ? 'Внутри внимания поворот запросов и ключей кодирует расстояние между токенами.' : 'Вектор позиции складывается с вектором токена.'],
    ['Внимание', attn + ' · ' + c.heads + '/' + c.kv_heads, internal, internal, parts.attention, 'softmax(QKᵀ / √d + маска) V',
      'Каждый токен получает информацию из доступного ему прошлого. Голов запросов ' + c.heads + ', голов ключей и значений ' + c.kv_heads + '.'],
    ['Сложение', 'Остаточная связь', internal, internal, 0, 'x ← x + Attention(Norm(x))', 'Сигнал из предыдущего слоя сохраняется и складывается с новым вкладом.'],
    ['Сеть FFN', activation + ' · ' + num(c.ffn), internal, internal, parts.ffn,
      c.activation === 'gelu' ? 'W₂ GELU(W₁x)' : 'W₂ (f(W₁x) ⊙ W₃x)',
      'Для каждой позиции сеть расширяет вектор до ' + num(c.ffn) + ' признаков, применяет нелинейность и возвращает его к исходной ширине. Вклад суммируется с входом.'],
    ['Нормализация', norm, internal, internal, parts.norm, c.norm === 'rmsnorm' ? 'w ⊙ x / √(mean(x²) + ε)' : 'w ⊙ (x − μ) / √(σ² + ε) + b',
      'Выравнивает масштаб активаций до внимания и FFN, а также перед выходом. Здесь учтены все нормализующие слои.'],
    ['Выход', c.tie_weights ? 'Общие веса' : 'Матрица', internal, logits, parts.output, c.tie_weights ? 'z = x Eᵀ' : 'z = x Wᵀ', c.tie_weights ? 'Проекция использует уже учтённую матрицу векторов.' : 'Проекция даёт оценку каждого возможного следующего токена.'],
    ['Логиты', 'Оценки', logits, logits, 0, 'zᵢ ∈ ℝ', 'Значения могут быть любыми числами. Чем больше логит, тем выше относительный шанс токена.'],
    ['Softmax', 'Вероятности', logits, logits, 0, 'pᵢ = exp(zᵢ) / Σ exp(zⱼ)', 'Превращает оценки в распределение вероятностей.'],
    ['Прогноз', 'Следующий токен', logits, input, 0, 't ~ p', 'Для генерации берётся последняя доступная позиция. Следующий токен выбирается по распределению или по максимуму.'],
  ]
  const [title, , source, result, count, formula, description] = nodes[selection]
  const full = title + (selection >= 4 && selection <= 6 ? ' · все блоки' : '')
  const focus = (next:number) => {
    const region = viewport.current
    const node = region?.querySelectorAll('button')[next]
    if (!region || !node) return
    choose(next)
    const box = region.getBoundingClientRect(), item = node.getBoundingClientRect()
    region.scrollBy({left:item.left + item.width/2 - box.left - box.width/2,
      behavior:window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'})
  }
  return <div className="stack">
    <div className="split"><strong>Декодер · {blocks} × Transformer</strong>
      <div className="row">
        <Button icon={Minus} className="slim" title="Уменьшить схему" onClick={() => setScale(Math.max(.7, scale - .1))}/>
        <span className="small muted">{num(scale * 100)} %</span>
        <Button icon={Plus} className="slim" title="Увеличить схему" onClick={() => setScale(Math.min(1.8, scale + .1))}/>
        <Button icon={Maximize2} className="slim" title="Исходный масштаб" onClick={() => setScale(1)}/>
      </div>
    </div>
    <div ref={viewport} className="network-scroll" tabIndex={0} role="region" aria-label="Схема сети. Стрелки влево и вправо меняют выбранный узел."
      onKeyDown={e => {
        if (!['ArrowLeft','ArrowRight','Home','End'].includes(e.key)) return
        e.preventDefault()
        const next = e.key === 'Home' ? 0 : e.key === 'End' ? nodes.length-1 :
          Math.min(nodes.length-1, Math.max(0,selection + (e.key === 'ArrowRight' ? 1 : -1)))
        focus(next)
        viewport.current?.querySelectorAll('button')[next]?.focus({preventScroll:true})
      }}
      onPointerDown={e => {
        if (e.target instanceof Element && e.target.closest('button')) return
        e.currentTarget.setPointerCapture(e.pointerId)
        drag.current = { start: e.clientX, from: e.currentTarget.scrollLeft }
      }}
      onPointerMove={e => { if (drag.current) e.currentTarget.scrollLeft = drag.current.from + drag.current.start - e.clientX }}
      onPointerUp={() => { drag.current = null }} onPointerCancel={() => { drag.current = null }}>
      <div className="network-sequence" style={{ zoom: scale }}>
        {nodes.map(([name, details], i) => <div className="network-stage" key={name}>
          {i > 0 && <ArrowRight/>}
          <button type="button" aria-pressed={i === selection} onClick={() => focus(i)}>
            <Operator index={i}/>{name}<small>{details}</small>
          </button>
        </div>)}
      </div>
    </div>
    <div className="network-jump">
      <Button icon={ChevronLeft} className="slim" variant="ghost" title="Предыдущий узел" disabled={selection === 0} onClick={() => focus(selection-1)}/>
      {nodes.map(([name],i) => <button type="button" key={name} title={name} aria-label={'К узлу «' + name + '»'} tabIndex={-1}
        aria-pressed={i === selection} onClick={() => focus(i)}/>)}
      <Button icon={ChevronRight} className="slim" variant="ghost" title="Следующий узел" disabled={selection === nodes.length-1} onClick={() => focus(selection+1)}/>
    </div>
    <div className="network-detail">
      <div className="stack tight"><h3>{full}</h3><code>{formula}</code><p className="secondary">{description}</p></div>
      <Readings rows={[['Вход', <code>{source}</code>], ['Выход', <code>{result}</code>], ['Параметры', num(count)], ['Веса в FP32', bytes(count * 4)]]}/>
    </div>
    <small>Упрощённая схема для одного микропакета. Число параметров суммируется по всем блокам. Адаптер учитывается в общей оценке отдельно.</small>
  </div>
}
