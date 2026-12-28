import { useState } from 'react'
import { Captions } from 'lucide-react'
import { num, type Item } from '../studio'
import { Button, Field, Modal, Notice, NumberField, PathInput } from '../ui'
import { useDraft } from '../reforge/useDraft'
import type { Context } from './flow'

export default function AutoCaption({data,ctx}:{data:Item,ctx:Context}) {
  const [open,show] = useState(false)
  const [draft,setDraft] = useDraft('imaging:captions:'+data.id, {
    path:'', only_empty:true, max_tokens:32, threads:2,
  })
  const edit = (values:Partial<typeof draft>)=>setDraft(old=>({...old,...values}))
  const valid = draft.path.trim() && Number.isInteger(draft.max_tokens) && draft.max_tokens>=1 && draft.max_tokens<=64 &&
    Number.isInteger(draft.threads) && draft.threads>=1 && draft.threads<=8
  function launch() {
    if (!valid || ctx.busy) return
    const params = {...draft,source:'caption',dataset:data.id,path:draft.path.trim()}
    ctx.run('import',params,ctx.ws.name.slice(0,142)+' · v'+((data.meta.revision||1)+1))
    show(false)
  }
  return <>
    <Button icon={Captions} data-learn="image-caption" disabled={ctx.busy} onClick={()=>show(true)}>Автоподписи</Button>
    {open && <Modal title="Подписи с помощью BLIP" className="im-auto-caption" onClose={()=>show(false)} actions={<>
      <Button onClick={()=>show(false)}>Отмена</Button>
      <Button icon={Captions} variant="primary" data-learn="image-caption-start"
        disabled={!valid||ctx.busy} onClick={launch}>Создать новую версию</Button>
    </>}>
      <div className="stack">
        <p>Изображений в наборе — {num(data.meta.count)}. Модель обработает их по одному на CPU. Исходная версия и теги сохранятся.</p>
        <PathInput kind="folder" value={draft.path} onChange={path=>edit({path})} label="Папка локальной модели BLIP"/>
        <small>Нужны config.json, model.safetensors и словарь WordPiece в vocab.txt или tokenizer.json. Модель не скачивается, фотографии остаются на компьютере.</small>
        <Field label="Какие подписи создать" hint={draft.only_empty ?
          'Заполните пропуски, чтобы сохранить ручные описания.' :
          'Новые описания заменят и ручные подписи. Старые останутся в предыдущей версии.'}>
          <select value={draft.only_empty?'empty':'all'} onChange={event=>edit({only_empty:event.target.value==='empty'})}>
            <option value="empty">Только для фото без подписи</option>
            <option value="all">Заменить все подписи в новой версии</option>
          </select>
        </Field>
        <div className="grid2">
          <NumberField label="Длина подписи" hint="Максимальное число токенов от 1 до 64." min={1} max={64} value={draft.max_tokens}
            onChange={max_tokens=>edit({max_tokens})}/>
          <NumberField label="Потоки CPU" hint="Уменьшите число потоков, если компьютер медленно отвечает." min={1} max={8} value={draft.threads}
            onChange={threads=>edit({threads})}/>
        </div>
        <Notice>Язык и точность зависят от модели. Проверьте каждую подпись в редакторе и исправьте ошибки до обучения.</Notice>
      </div>
    </Modal>}
  </>
}
