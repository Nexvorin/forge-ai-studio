import { useEffect, useRef, useState } from 'react'
import { Camera, Square, Video } from 'lucide-react'
import { api, errorText } from '../studio'
import { Button, Notice } from '../ui'
import { Example, type Prediction, type Result } from './Visuals'

type Feed={controller:AbortController,session?:string,stream?:MediaStream,objectURL?:string,timer?:number}
type Props={model:string,camera:boolean,threshold:number}

export default function Live({model,camera,threshold}:Props){
  const media=useRef<HTMLVideoElement>(null)
  const input=useRef<HTMLInputElement>(null)
  const work=useRef<Feed|null>(null)
  const thresholdValue=useRef(threshold)
  thresholdValue.current=threshold
  const [status,setStatus]=useState<'idle'|'opening'|'live'>('idle')
  const [example,show]=useState<Result>()
  const [error,setError]=useState('')
  const [filename,file]=useState('')

  function clear(){
    const job=work.current
    if(!job)return
    work.current=null
    job.controller.abort()
    window.clearTimeout(job.timer)
    job.stream?.getTracks().forEach(track=>track.stop())
    if(media.current){
      media.current.pause()
      media.current.srcObject=null
      media.current.removeAttribute('src')
      media.current.load()
    }
    if(job.objectURL)URL.revokeObjectURL(job.objectURL)
    if(job.session)void api('vision_end',{session:job.session}).catch(()=>{})
  }
  function stop(){
    clear();setStatus('idle');show(undefined)
  }
  useEffect(()=>{
    function visibility(){if(document.hidden)stop()}
    document.addEventListener('visibilitychange',visibility)
    window.addEventListener('pagehide',stop)
    return ()=>{
      clear()
      document.removeEventListener('visibilitychange',visibility)
      window.removeEventListener('pagehide',stop)
    }
  },[])
  async function begin(){
    const video=media.current
    if(!video||work.current)return
    const job:Feed={controller:new AbortController()}
    work.current=job
    setStatus('opening');setError('')
    function fail(e:unknown){
      if(work.current!==job)return
      stop()
      setError(e instanceof DOMException?
        (camera?'Не удалось включить камеру. Проверьте разрешение и закройте другие приложения камеры.':
          'Видео не поддерживается. Выберите локальный файл WebM или другой совместимый формат.'):errorText(e))
    }
    try{
      if(camera){
        if(!navigator.mediaDevices?.getUserMedia)throw Error('Камера недоступна на этом устройстве.')
        if(window.forge && !await window.forge.allowCamera?.())throw Error('Доступ к камере не разрешён.')
        if(work.current!==job)return
        const stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480}},audio:false})
        if(work.current!==job){stream.getTracks().forEach(t=>t.stop());return}
        job.stream=stream
        video.srcObject=stream
        stream.getVideoTracks()[0]?.addEventListener('ended',()=>{if(work.current===job)stop()},{once:true})
      }else{
        const source=input.current?.files?.[0]
        if(!source)throw Error('Выберите видеофайл.')
        job.objectURL=URL.createObjectURL(source)
        video.src=job.objectURL
      }
      const result=await api<{session:string}>('vision_session',{model})
      if(work.current!==job){void api('vision_end',result).catch(()=>{});return}
      job.session=result.session
      await video.play()
      if(work.current!==job)return
      const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d',{alpha:false})
      if(!ctx)throw Error('Не удалось подготовить кадр.')
      setStatus('live')
      let previousTime=-1
      const next=async()=>{
        if(work.current!==job)return
        try{
          if(video.readyState>=2&&video.videoWidth>0&&video.videoHeight>0&&video.currentTime!==previousTime){
            const scale=Math.min(1,768/video.videoWidth,720/video.videoHeight)
            canvas.width=Math.max(1,Math.floor(video.videoWidth*scale))
            canvas.height=Math.max(1,Math.floor(video.videoHeight*scale))
            previousTime=video.currentTime
            ctx.drawImage(video,0,0,canvas.width,canvas.height)
            const frame=canvas.toDataURL('image/jpeg',.88)
            const {prediction}=await api<{prediction:Prediction}>('vision_frame',
              {session:job.session,frame,threshold:thresholdValue.current},job.controller.signal)
            if(work.current===job)show({name:camera?'Камера':filename,image:frame,prediction})
          }
          if(work.current===job)job.timer=window.setTimeout(next,180)
        }catch(e){fail(e)}
      }
      void next()
    }catch(e){fail(e)}
  }
  return <div className="stack">
    <Notice>Кадры обрабатываются на этом компьютере. Студия не записывает их на диск и не отправляет в интернет. Звук отключён.</Notice>
    {!camera&&<input type="file" accept="video/*" ref={input} disabled={status!=='idle'}
      aria-label="Выберите видеофайл" onChange={e=>file(e.target.files?.[0]?.name||'')}/>}
    <div className="row">
      {status==='idle'?<Button icon={camera?Camera:Video} variant="primary" disabled={!camera&&!filename} onClick={begin}>
        {camera?'Включить камеру и проверять кадры локально':'Проверить видео локально'}
      </Button>:<>
        <Button icon={Square} variant="danger" onClick={stop}>{camera?'Выключить камеру':'Закрыть видео'}</Button>
        {status==='opening'&&<small role="status">Загружаем модель для проверки…</small>}
      </>}
    </div>
    {error&&<Notice tone="error">{error}</Notice>}
    <video ref={media} className="v-player" hidden={status!=='live'} controls={!camera} playsInline muted
      disableRemotePlayback disablePictureInPicture controlsList="nodownload noremoteplayback"/>
    {example&&<><h3>Последний проверенный кадр</h3><Example sample={example}/></>}
  </div>
}
