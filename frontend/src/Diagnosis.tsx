import { useState } from 'react'
import { num, type Dict } from './studio'
import { Field, Notice } from './ui'
import './diagnosis.css'

type Probability = {id:number,piece:string,probability:number,raw_probability:number}
type Layer = { layer:number, head:number, mean:number, rms:number, attention:number[][], activation:number[], prefix_mass?:number[] }
export function Probabilities({ entries }: { entries:Probability[] }) {
  if (!entries?.length) return <Notice>Движок не передал вероятности этой позиции.</Notice>
  const max = Math.max(...entries.map(row => Math.max(row.probability,row.raw_probability)))
  return <div className="stack">
    <div className="split">
      <h3>Варианты следующего токена</h3>
      <small>Шкала до {num(max * 100,4)} %</small>
    </div>
    <div className="table-wrap">
      <table className="next-tokens">
        <thead><tr><th>Токен</th><th>ID</th><th>Исходно</th><th>После фильтров</th><th>Сравнение</th></tr></thead>
        <tbody>{entries.map(row => <tr key={row.id}>
          <td><code>{JSON.stringify(row.piece)}</code></td><td>{row.id}</td>
          <td>{num(row.raw_probability * 100,5)} %</td><td>{num(row.probability * 100,5)} %</td>
          <td><div className="comparison-bars">
            <span style={{width:row.raw_probability / max * 100 + '%'}}/>
            <span style={{width:row.probability / max * 100 + '%'}}/>
          </div></td>
        </tr>)}</tbody>
      </table>
    </div>
    <small>Синим показана вероятность до настройки выборки, зелёным — после температуры, Top-K, Top-P и Min-P. В таблице только верхние варианты в начале вызова. Сумма может быть меньше 100 %.</small>
  </div>
}

function Attention({ layer,pieces,ids }: {layer:Layer,pieces:string[],ids:number[]}) {
  const matrix = layer.attention
  const n = matrix.length
  const [row,setRow] = useState(n-1)
  const [column,setColumn] = useState(0)
  const point = (i:number,j:number) => {
    setRow(Math.max(0,Math.min(n-1,i)))
    setColumn(Math.max(0,Math.min(n-1,j)))
  }
  const token = (i:number) => (i+1) + ' · ' + JSON.stringify(pieces[i]) + ' · ID ' + ids[i]
  const peak = Math.max(...layer.activation.map(Math.abs),1e-12)
  return <div className="stack">
    <div className="heat-layout">
      <svg className="attention-map" role="group" tabIndex={0} aria-label="Внимание. Перемещайтесь по позициям стрелками."
        viewBox={'0 0 ' + n + ' ' + n}
        onPointerMove={e => {
          const box = e.currentTarget.getBoundingClientRect()
          point(Math.floor((e.clientY-box.top)*n/box.height),Math.floor((e.clientX-box.left)*n/box.width))
        }}
        onKeyDown={e => {
          if (!e.key.startsWith('Arrow')) return
          e.preventDefault()
          point(row + Number(e.key === 'ArrowDown') - Number(e.key === 'ArrowUp'),
            column + Number(e.key === 'ArrowRight') - Number(e.key === 'ArrowLeft'))
        }}>
        <title>Голова {layer.head} · строки запросов и столбцы ключей</title>
        {matrix.map((values,i) => <g key={i}>{values.slice(0,i+1).map((v,j) =>
          <rect key={j} x={j} y={i} width={1} height={1} fill="var(--accent)" fillOpacity={Math.sqrt(Math.max(0,v))}/>)}</g>)}
        <rect x={column+.03} y={row+.03} width={.94} height={.94} fill="none" stroke="#fff" vectorEffect="non-scaling-stroke" strokeWidth={1.5}/>
      </svg>
      <div className="stack tight">
        <small>Строка · запрос</small>
        <select aria-label="Позиция запроса" value={row} onChange={e => setRow(+e.target.value)}>
          {pieces.map((_,i) => <option value={i} key={i}>{token(i)}</option>)}
        </select>
        <small>Столбец · ключ</small>
        <select aria-label="Позиция ключа" value={column} onChange={e => setColumn(+e.target.value)}>
          {pieces.map((_,i) => <option value={i} key={i}>{token(i)}</option>)}
        </select>
        <strong className="accent" aria-live="polite">{column > row ? 'Будущая позиция закрыта маской' : 'Вес внимания · ' + num(matrix[row]?.[column],7)}</strong>
        {!!layer.prefix_mass?.[row] && <small>На более ранние токены в этой строке приходится {num(layer.prefix_mass[row] * 100,4)} % веса.</small>}
        <small>Голова {layer.head}. Каждая строка показывает распределение весов запроса по доступным ключам. Яркость пропорциональна квадратному корню веса.</small>
      </div>
    </div>
    <h3>Активации последней позиции</h3>
    <small>Среднее {num(layer.mean,6)} · среднеквадратичное значение {num(layer.rms,6)}. Первые {num(layer.activation.length)} компонент показаны относительно максимума модуля.</small>
    <div className="activations" aria-hidden="true">
      {layer.activation.map((v,i) => <span key={i} className={v < 0 ? 'negative' : ''} title={i + ' · ' + num(v,7)}
        style={{height:Math.abs(v) * 50 / peak + '%'}}/>)}
    </div>
    <details><summary>Значения компонент</summary>
      <div className="table-wrap"><table><thead><tr><th>Индекс</th><th>Значение</th></tr></thead>
        <tbody>{layer.activation.map((v,i) => <tr key={i}><td>{i}</td><td>{num(v,7)}</td></tr>)}</tbody></table></div>
    </details>
  </div>
}

export default function Diagnosis({ result }: {result:Dict}) {
  const [index,setIndex] = useState(0)
  const layers:Layer[] = result.layers || []
  return <div className="stack">
    <Probabilities entries={result.probabilities}/>
    {layers.length > 0 && <>
      <hr/>
      <div className="split"><h3>Карта внимания</h3><small>Во входе {num(result.input_tokens)} токенов, отброшено {num(result.truncated)}</small></div>
      {result.hidden_tokens > 0 && <small>На карте последние 64 токена. Учтено ещё {num(result.hidden_tokens)} ранних токенов.</small>}
      <Notice>Веса внимания показывают связи позиций одной головы. Они не объясняют все причины выбора ответа.</Notice>
      <Field label="Слой">
        <select value={index} onChange={e => setIndex(+e.target.value)}>
          {layers.map((layer,i) => <option key={i} value={i}>Слой {layer.layer}</option>)}
        </select>
      </Field>
      <Attention key={index} layer={layers[index]} ids={result.ids} pieces={result.pieces}/>
    </>}
  </div>
}
