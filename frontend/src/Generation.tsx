import { useState } from 'react'
import { Star } from 'lucide-react'
import { api, bytes, deviceName, duration, num, units, useAction, useStudio, type Dict, type Item } from './studio'
import { Field, Meter, Notice, Readings, Toggle } from './ui'
import { DeviceField, hasAdapter, NumericOptions } from './modelTools'
import './generation.css'

export const visibleText = (text:string) => text.replace(/[\x00-\x08\x0B-\x1F\x7F]/g, ch => '\\x' + ch.charCodeAt(0).toString(16).padStart(2,'0'))
export const tokenCount = (n:number) => num(n) + ' ' + (n===1 && document.documentElement.lang==='en' ? 'token' : 'ток.')

export const defaultGeneration: Dict = {
  device:'cpu',temperature:.7,top_p:.95,top_k:40,min_p:0,repetition_penalty:1.1,max_tokens:64,
  seed:42,chat:true,stop:[],adapter:true,threads:1,system:'',context:0,
}

export function GenerationOptions({ value,set,model,cpuOnly,hasLoRA }: {
  value:Dict, set:(v:Dict)=>void, model?:Item, cpuOnly?:boolean, hasLoRA?:boolean
}) {
  const { state } = useStudio()
  const [stops,setStops] = useState<string>(value.stop.join('\n'))
  const update = (key:string,v:unknown) => set({ ...value, [key]:v })
  const linked = cpuOnly || Boolean(model?.meta.inference_only)
  return <div className="stack">
    <DeviceField value={value.device} onChange={v => update('device',v)} cpuOnly={linked}
      hint={linked ? 'GGUF работает через llama.cpp на CPU.' : undefined}/>
    <Field label="Системная инструкция" hint="Учитывается в доступном контексте модели.">
      <textarea rows={3} value={value.system} onChange={e => update('system',e.target.value)}/>
    </Field>
    <h3>Выбор следующего токена</h3>
    <NumericOptions values={value} onChange={update} fields={[
      ['temperature','Температура',0,10,'Чем выше, тем разнообразнее варианты. При 0 выбирается самый вероятный.','any'],
      ['max_tokens','Новых токенов',1,32768,'До границы контекста.'],
      ['top_p','Top-P',.000001,1,'Оставить наиболее вероятные токены до заданной суммы вероятностей.','any'],
      ['top_k','Top-K',0,1048576,'Ограничить выбор первыми K токенами. 0 отключает фильтр.'],
      ['min_p','Min-P',0,1,'Отсечь варианты с вероятностью ниже этой доли от вероятности лидера.','any'],
      ['repetition_penalty','Штраф за повторы',.1,10,'1 отключает штраф.','any'],
    ]}/>
    <h3>Контекст и воспроизводимость</h3>
    <NumericOptions values={value} onChange={update} fields={[
      ['seed','Начальное число',0,Number.MAX_SAFE_INTEGER],
      ['context','Контекст',0,model?.meta.config?.context || 131072,'0 для автоматического выбора.'],
      ['threads','Потоки CPU',1,Math.min(state.hardware.cpu.threads || 256,256)],
    ]}/>
    {value.context === 1 && <Notice tone="warn">Выберите контекст от двух токенов или укажите 0.</Notice>}
    <Field label="Стоп-строки" hint="По одной на строку. До 32 строк по 512 символов.">
      <textarea rows={2} value={stops} onChange={e => {
        setStops(e.target.value)
        update('stop', e.target.value.split('\n').filter(Boolean))
      }}/>
    </Field>
    <Toggle checked={value.chat} onChange={v => update('chat',v)}>Формат диалога с ролями</Toggle>
    {(hasLoRA || hasAdapter(model)) && <Toggle checked={value.adapter} onChange={v => update('adapter',v)}>Включить адаптер LoRA</Toggle>}
    {hasAdapter(model) && <small>Чтобы выбрать другой адаптер, подключите его к исходным весам в «Моих моделях» и выберите новую версию.</small>}
  </div>
}

const reasons: Record<string,string> = {
  eos:'Конец ответа', stopped:'Остановлено вручную', length:'Достигнут лимит', context:'Исчерпан контекст',
  stop:'Стоп-строка', max_tokens:'Достигнут лимит', stop_string:'Стоп-строка', token:'Специальный токен',
}
export function AnswerStats({ result, compact, backend }: { result: Dict, compact?: boolean, backend?: string }) {
  const context = result.context
  const usage = context ? (result.input_tokens + result.output_tokens) / context : null
  const rows = <div className="stack tight answer-stats">
    <Readings rows={[
      ['Движок',backend || result.backend || 'PyTorch'], ['Устройство',deviceName(result.device)],
      ['Скорость', units(result.tps,'ток/с',2)], ['Первый токен',units(result.ttft_ms,'мс',1)],
      ['Загрузка', result.load_seconds == null ? 'Нет данных' : units(result.load_seconds,'с',3)],
      ['Генерация',result.elapsed >= 60 ? duration(result.elapsed) : units(result.elapsed,'с',3)],
      ['Вход / выход',num(result.input_tokens) + ' / ' + num(result.output_tokens)],
      ['RAM процесса',bytes(result.process_ram)],
      ...(result.device === 'cpu' ? [] : [['Пик VRAM',bytes(result.peak_vram_bytes)], ['Энергия GPU',units(result.energy_kwh,'кВт·ч',6)]] as [string,string][]),
      ['Завершение',reasons[result.finish_reason] || result.finish_reason],
    ]}/>
    {usage != null && Number.isFinite(usage) && <>
      <div className="split"><small>Контекст · {num(result.input_tokens + result.output_tokens)} / {num(context)}</small><small>{num(usage * 100,1)} %</small></div>
      <Meter label="Занято в контексте" value={usage}/>
    </>}
    {!!result.truncated && <small className="warning">Отброшено входных токенов · {num(result.truncated)}</small>}
  </div>
  return compact ? <details className="answer-summary"><summary>{units(result.tps,'ток/с',1)} · {tokenCount(result.output_tokens)} · {deviceName(result.device)} · Подробнее</summary>{rows}</details> : rows
}

export function Rating({ id, score, onChange }: { id:string, score?:number, onChange?:(n:number)=>void }) {
  const { run,busy } = useAction()
  const [selected,setSelected] = useState(score || 0)
  const [preview,setPreview] = useState(0)
  return <div className="rating" role="group" aria-label="Ваша оценка" onPointerLeave={() => setPreview(0)}>
    {[1,2,3,4,5].map(n => <button type="button" key={n} disabled={busy} className={n <= (preview || selected) ? 'marked' : ''}
      title={'Оценить на ' + n + ' из 5'} aria-pressed={n === selected} onPointerEnter={() => setPreview(n)} onClick={() => run(async () => {
        await api('rate',{ id, score:n })
        setSelected(n)
        onChange?.(n)
      })}><Star aria-hidden="true"/></button>)}
  </div>
}
