import { useEffect, useId, useMemo, useRef, useState, type PointerEvent } from 'react'
import { ChartLine, Download, Expand, Minus, Plus, Table2 } from 'lucide-react'
import { dateTime, exportText, num, units, useAction, useStudio, type Dict } from './studio'
import { Button, Empty, Modal, Toggle } from './ui'
import './chart.css'

export type Series = { key: string, name: string, color?: string, sparse?: boolean }
type ChartProps = {
  data: Dict[], series: Series[], axis?: 'step' | 'time', digits?: number, unit?: string,
  title: string, large?: boolean, controls?: boolean, smooth?: boolean, fixed?: [number, number]
}
type Point = { x: number, y: number }
const colors = ['var(--accent)', 'var(--ok)', 'var(--violet)', 'var(--warn)', 'var(--danger)']
const round = (n: number) => Math.round(n * 10) / 10
const line = (points: Point[]) => points.map((p, i) => (i === 0 ? 'M' : 'L') + round(p.x) + ' ' + round(p.y)).join(' ')
const tick = (value: number, precision: number) => {
  if (Math.abs(value) > 0 && Math.abs(value) < .0001) return value.toExponential(1)
  if (Math.abs(value) >= 1e6) return num(value / 1e6, 2) + ' млн'
  if (Math.abs(value) >= 1e4) return num(value / 1000, 1) + ' тыс.'
  return num(value, precision)
}
function bounds(values: number[], fixed?: [number, number]) {
  if (fixed) return fixed
  let lo = Infinity, hi = -Infinity
  for (const value of values) { lo = Math.min(lo, value); hi = Math.max(hi, value) }
  if (!Number.isFinite(lo)) return [0, 1]
  const pad = hi === lo ? (Math.abs(hi) || 1) * .05 : (hi - lo) * .08
  return [lo >= 0 ? Math.max(0, lo - pad) : lo - pad, hi + pad]
}

function divisions(lo: number, hi: number, maximum: number, axis?: 'time' | 'step') {
  if (lo === hi) return [lo]
  const rough = (hi - lo) / Math.max(1, maximum)
  const base = 10 ** Math.floor(Math.log10(rough))
  const interval = axis === 'time'
    ? [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 21600, 43200].find(n => n >= rough) || 86400
    : Math.max(axis === 'step' ? 1 : 0, (rough / base <= 1 ? 1 : rough / base <= 2 ? 2 : rough / base <= 2.5 ? 2.5 : rough / base <= 5 ? 5 : 10) * base)
  const offset = Math.ceil(lo / interval)
  return Array.from({ length: Math.max(0, Math.min(40, Math.floor(hi / interval) - offset + 1)) }, (_, i) => (offset + i) * interval)
}

export default function Chart({ data, series, axis = 'step', digits = 4, unit = '', title, large, controls, smooth = false, fixed }: ChartProps) {
  const { toast } = useStudio()
  const { run,busy } = useAction()
  const wrap = useRef<HTMLDivElement>(null)
  const drag = useRef<{ x: number, start: number } | null>(null)
  const id = useId().replace(/[^a-z0-9]/gi, '')
  const [width, setWidth] = useState(0)
  const [hover, setHover] = useState<number | null>(null)
  const [table, setTable] = useState(false)
  const [ema, setEma] = useState(smooth)
  const [hidden, setHidden] = useState<string[]>([])
  const [zoom, setZoom] = useState<{ start: number, size: number } | null>(null)
  const [offset, setOffset] = useState(0)
  const key = series.map(s => s.key).join(',')
  useEffect(() => { setHidden([]); setHover(null); setZoom(null); setOffset(0) }, [key, axis, data[0]?.[axis]])
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width))
    observer.observe(wrap.current!)
    return () => observer.disconnect()
  }, [])
  const valid = useMemo(() => data.filter(d => Number.isFinite(d[axis])), [data, axis])
  const size = Math.min(valid.length, zoom?.size ?? valid.length)
  const start = Math.max(0, Math.min(valid.length - size, zoom?.start ?? 0))
  const visible = size === valid.length ? valid : valid.slice(start, start + size)
  const height = large ? (width < 500 ? 230 : 300) : width < 500 ? 180 : 210
  const left = Math.min(width * .28, digits > 4 || unit || axis === 'time' ? 72 : 52)
  const right = width - 12
  const top = 14, bottom = height - 28
  const columns = series.map((s, i) => ({ ...s, color: s.color ?? colors[i % colors.length] }))
  const shown = columns.filter(s => !hidden.includes(s.key))
  const values: number[] = []
  for (const row of visible) for (const s of shown) if (Number.isFinite(row[s.key])) values.push(row[s.key])
  const [lo, hi] = bounds(values, fixed)
  const axisStart = visible[0]?.[axis] ?? 0
  const axisEnd = visible.at(-1)?.[axis] ?? 1
  const x = (v: number) => axisStart === axisEnd ? (left + right) / 2 : left + (v - axisStart) * (right - left) / (axisEnd - axisStart)
  const y = (v: number) => bottom - (v - lo) * (bottom - top) / (hi - lo)
  const axisLabel = (v: number) => axis === 'step' ? num(v) : dateTime(v, true)
  const tooltipIndex = hover == null ? -1 : Math.min(size - 1, hover)
  const cursor = visible[tooltipIndex]
  const xTicks = Math.min(size, Math.max(2, Math.floor((right - left) / (axis === 'step' ? 94 : 108)) + 1))
  const ticks = divisions(axisStart, axisEnd, xTicks, axis)
  const horizontal = divisions(lo, hi, width > 550 ? 7 : 5)
  const precision = Math.max(0, Math.ceil(-Math.log10((hi - lo) / 4)) + 1)
  const paths = shown.map(s => {
    const raw: Point[][] = [], avg: Point[][] = []
    let mean = 0
    let gap = true
    for (const row of visible) {
      const value = row[s.key]
      if (!Number.isFinite(value)) {
        if (!s.sparse) gap = true
        continue
      }
      if (gap) { raw.push([]); avg.push([]); mean = value; gap = false }
      const sampleX = x(row[axis])
      mean += .15 * (value - mean)
      raw.at(-1)!.push({ x: sampleX, y: y(value) })
      avg.at(-1)!.push({ x: sampleX, y: y(mean) })
    }
    return { ...s, raw, avg, count: raw.reduce((n,line) => n + line.length,0), smoothing: ema && !s.sparse && size > 2 }
  })
  function changeZoom(factor: number, center = tooltipIndex >= 0 ? tooltipIndex : size / 2) {
    const next = Math.max(3, Math.round(size * factor))
    const from = Math.max(0, Math.min(valid.length - next, start + Math.round(center * (1 - next / size))))
    setZoom(next >= valid.length ? null : { start: from, size: next })
    setHover(null)
  }
  function move(event: PointerEvent<SVGSVGElement>) {
    const { left: origin } = event.currentTarget.getBoundingClientRect()
    if (drag.current && zoom) {
      const delta = Math.round((event.clientX - drag.current.x) * size / (right - left))
      setZoom({ size, start: Math.max(0, Math.min(valid.length - size, drag.current.start - delta)) })
      setHover(null)
      return
    }
    const at = event.clientX - origin
    let index = 0
    for (let i = 1; i < size; i++) {
      if (Math.abs(x(visible[i][axis]) - at) < Math.abs(x(visible[index][axis]) - at)) index = i
    }
    setHover(index)
  }
  const focusRow = cursor || visible.at(-1)
  function download() {
    run(async () => {
      const columns = shown.map(s => '"Ряд · ' + (s.name + (unit ? ', ' + unit : '')).replaceAll('"','""').replaceAll(/[\r\n]/g,' ') + '"')
      const header = [axis === 'time' ? 'Время Unix, с' : 'Шаг',...columns].join(';')
      const rows = visible.map(row => [row[axis],...shown.map(s => row[s.key])].map(value => Number.isFinite(value) ? numberString(value) : '').join(';'))
      const file = await exportText('forge-' + axis + '-series.csv','\uFEFF' + [header,...rows].join('\r\n'),'text/csv;charset=utf-8')
      if (file) toast('Исходные значения видимого участка сохранены')
    })
  }
  const describe = (row?: Dict) => row ? [axisLabel(row[axis]), ...shown.map(s => s.name + ' ' + units(row[s.key], unit, digits))].join(', ') : 'Нет данных'
  return <figure className="signal" aria-label={title} data-learn="chart-value">
    <div className="signal-head">
      <div className="row">
        {columns.map(s => <button key={s.key} type="button" aria-pressed={!hidden.includes(s.key)}
          disabled={series.length === 1 || (shown.length === 1 && shown[0].key === s.key)}
          title={series.length > 1 ? 'Скрыть или показать ряд' : s.name}
          onClick={() => setHidden(h => h.includes(s.key) ? h.filter(key => key !== s.key) : [...h, s.key])}>
          <i style={{ backgroundColor: s.color }}/>{s.name}
          {s.sparse && !hidden.includes(s.key) && <small>{num(paths.find(p => p.key === s.key)?.count)}</small>}
        </button>)}
        {unit && <small>{unit}</small>}
      </div>
      {size > 0 && <div className="row chart-actions">
        {controls && shown.some(s => !s.sparse) && <Toggle checked={ema} onChange={setEma} hint="Экспоненциальное среднее с коэффициентом 0,15. Тонкая линия показывает исходные значения.">Сгладить</Toggle>}
        {controls && <>
          <Button variant="ghost" className="slim" icon={Minus} title="Уменьшить масштаб" disabled={!zoom} onClick={() => changeZoom(2)}/>
          <Button variant="ghost" className="slim" icon={Plus} title="Увеличить масштаб" disabled={size <= 3} onClick={() => changeZoom(.5)}/>
          <Button variant="ghost" className="slim" icon={Expand} title="Показать весь диапазон" disabled={!zoom} onClick={() => setZoom(null)}/>
        </>}
        <Button variant="ghost" className="slim" icon={Table2} title="Точные значения" onClick={() => { setOffset(0); setTable(true) }}/>
        {controls && <Button variant="ghost" className="slim" icon={Download} title="Видимый участок в CSV" busy={busy} onClick={download}/>}
      </div>}
    </div>
    <div ref={wrap} className="signal-plot">
      {!values.length ? <Empty icon={ChartLine} title="Нет измерений">График появится, когда поступят показания.</Empty> :
        width > 100 && <>
          <svg viewBox={'0 0 ' + width + ' ' + height} width={width} height={height}
            role="slider" aria-label={title + '. Выбор точки стрелками'} aria-valuemin={1} aria-valuemax={size}
            aria-valuenow={cursor ? tooltipIndex + 1 : size} aria-valuetext={describe(focusRow)}
            className={zoom ? 'zoomed' : ''} tabIndex={0}
            onPointerMove={move}
            onPointerDown={e => {
              move(e)
              window.dispatchEvent(new CustomEvent('forge-learn',{detail:'chart-read'}))
              if (zoom) { drag.current = { x: e.clientX, start }; e.currentTarget.setPointerCapture(e.pointerId) }
            }}
            onPointerUp={() => { drag.current = null }}
            onPointerCancel={() => { drag.current = null; setHover(null) }}
            onPointerLeave={e => { if (e.pointerType !== 'touch') setHover(null) }}
            onBlur={() => setHover(null)}
            onDoubleClick={() => { if (controls) changeZoom(zoom ? valid.length / size : .5) }}
            onKeyDown={e => {
              if (e.key === 'Escape') setHover(null)
              if (e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'Home' || e.key === 'End') {
                e.preventDefault()
                window.dispatchEvent(new CustomEvent('forge-learn',{detail:'chart-read'}))
                setHover(e.key === 'Home' ? 0 : e.key === 'End' ? size - 1 :
                  Math.min(size - 1, Math.max(0, (cursor ? tooltipIndex : size - 1) + (e.key === 'ArrowLeft' ? -1 : 1))))
              }
            }}>
            <defs>
              <linearGradient id={'fill' + id} x1="0" x2="0" y1="0" y2="1">
                <stop offset="0%" stopColor={shown[0]?.color} stopOpacity=".62"/>
                <stop offset="100%" stopColor={shown[0]?.color} stopOpacity=".045"/>
              </linearGradient>
            </defs>
            {ticks.map((v,i)=><line key={i} x1={x(v)} x2={x(v)} y1={top} y2={bottom} stroke="var(--control)" opacity=".62" strokeDasharray="4 4"/>)}
            <path d={'M'+left+' '+top+'V'+bottom+'H'+right} fill="none" stroke="var(--secondary)"/>
            {horizontal.map((v, i) => {
              return <g key={i}>
                <line x1={left} x2={right} y1={y(v)} y2={y(v)} stroke="var(--control)" strokeDasharray={i ? '3 4' : undefined}/>
                <text x={0} y={y(v) + 4}>{tick(v, precision)}{unit==='%'?'%':''}</text>
              </g>
            })}
            {ticks.map((v, i) => <text key={i} x={x(v)} y={height - 5} textAnchor={x(v) > width - 38 ? 'end' : 'middle'}>{axisLabel(v)}</text>)}
            {paths.map((s, i) => <g key={s.key}>
              {s.raw.map((raw, j) => {
                const points = s.smoothing ? s.avg[j] : raw
                const last = points.at(-1)!
                const d = line(points)
                return <g key={j}>
                  {!i && points.length > 1 && <path d={d + 'L' + last.x + ' ' + bottom + 'H' + points[0].x + 'Z'} fill={'url(#fill' + id + ')'}/>}
                  {s.smoothing && <path d={line(raw)} fill="none" stroke={s.color} strokeWidth="1" opacity=".4"/>}
                  <path d={d} fill="none" stroke={s.color} strokeWidth={s.sparse ? 1.5 : 1.9} strokeLinejoin="round" strokeLinecap="round" strokeDasharray={s.sparse ? '5 3' : undefined}/>
                  {(s.sparse && raw.length < 80 ? raw : [last]).map((p, k) => <circle key={k} cx={p.x} cy={p.y} r={s.sparse && raw.length > 10 ? 2.8 : 4} fill={s.color} stroke="var(--panel)" strokeWidth="1.4"/>)}
                </g>
              })}
            </g>)}
            {!cursor && shown.length===1 && size>1 && Number.isFinite(visible[size-1][shown[0].key]) && <g pointerEvents="none" className="chart-last" transform={'translate('+right+' '+y(visible[size-1][shown[0].key])+')'}>
              <rect x="-58" y={y(visible[size-1][shown[0].key])<38?9:-33} width="65" height="23" rx="6" fill="#392866" stroke={shown[0].color}/>
              <text x="-26" y={y(visible[size-1][shown[0].key])<38?25:-17} textAnchor="middle">{num(visible[size-1][shown[0].key],2)}</text>
            </g>}
            {cursor && <g>
              <line x1={x(cursor[axis])} x2={x(cursor[axis])} y1={top} y2={bottom} stroke="var(--muted)" strokeDasharray="3 3"/>
              {shown.map(s => Number.isFinite(cursor[s.key]) && <circle key={s.key} cx={x(cursor[axis])} cy={y(cursor[s.key])} r={4.5} stroke="var(--panel)" fill={s.color} strokeWidth="2"/>)}
            </g>}
          </svg>
          {cursor && <div className="signal-tooltip" style={x(cursor[axis]) > width / 2 ? { right: width - x(cursor[axis]) + 12 } : { left: x(cursor[axis]) + 12 }}>
            <strong>{axis === 'step' && 'Шаг '}{axisLabel(cursor[axis])}</strong>
            {shown.map(s => <div key={s.key}><span style={{ color: s.color }}>{s.name}</span><span>{units(cursor[s.key], unit, digits)}</span></div>)}
          </div>}
        </>}
    </div>
    {size > 0 && <figcaption className="split">
      <span>{axis === 'time' ? 'Местное время' : 'Шаги'} · {axisLabel(axisStart)}{axisStart !== axisEnd && '–' + axisLabel(axisEnd)}</span>
      {zoom && <span>Перетащите график для сдвига</span>}
      {paths.some(p => p.smoothing) && <span>Сглаживание 0,15 · тонкая линия — исходные данные</span>}
      {paths.some(p => p.sparse && p.count > 1) && <span>Пунктир соединяет отдельные замеры</span>}
    </figcaption>}
    {controls && axis === 'step' && !!values.length && <div className="signal-stats" role="group" aria-label="Исходные значения видимого участка">
      {shown.map(s => {
        const readings = visible.map(row => row[s.key]).filter(Number.isFinite)
        if (!readings.length) return null
        return <div key={s.key}>
          <span style={{color:s.color}}>{s.name}</span>
          <span>Мин. <b>{num(Math.min(...readings),digits)}</b></span>
          <span>Макс. <b>{num(Math.max(...readings),digits)}</b></span>
          <span>Последнее <b>{num(readings.at(-1),digits)}</b></span>
        </div>
      })}
    </div>}
    {table && <Modal title={title} className="wide" onClose={() => setTable(false)} actions={<>
      <small>{num(offset + 1)}–{num(Math.min(offset + 50, size))} из {num(size)}</small>
      <Button disabled={offset === 0} onClick={() => setOffset(offset - 50)}>Назад</Button>
      <Button disabled={offset + 50 >= size} onClick={() => setOffset(offset + 50)}>Дальше</Button>
    </>}>
      <div className="table-wrap"><table>
        <thead><tr><th>{axis === 'step' ? 'Шаг' : 'Время'}</th>{columns.map(s => <th key={s.key} className="num">{s.name} {unit}</th>)}</tr></thead>
        <tbody>{visible.slice().reverse().slice(offset, offset + 50).map((row, i) => <tr key={i}><td>{axisLabel(row[axis])}</td>
          {columns.map(s => <td key={s.key} className="num mono">{numberString(row[s.key])}</td>)}</tr>)}</tbody>
      </table></div>
    </Modal>}
  </figure>
}

function numberString(value: unknown) {
  return typeof value === 'number' && Number.isFinite(value) ? String(value).replace('.', ',') : 'Нет данных'
}
