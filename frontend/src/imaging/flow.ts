import type { Dict, Item, Job, StudioState } from '../studio'

export type Picture = {
  index:number, name:string, width:number, height:number, caption:string, tags:string[], issues:string[]
}
export type Edit = {
  index:number, caption?:string, tags?:string[], crop?:number[], resize?:number[], keep_ratio?:boolean, exclude?:boolean,
  group?:string, replace_tags?:boolean,
}
export type Catalog = {rows:Picture[], groups:Record<string,number>, group_count:number, total:number}
export type Stroke = {size:number, erase:boolean, points:[number,number][]}
export type Workspace = {
  name:string, step:number, dataset:string, selection:string, train:Dict, options:Dict, result:string, job:string,
  pending:string, exportJob:string, preset:string, changes:Record<number,Edit>, page:number, index:number, group:string,
}
export type Change = (next:Partial<Workspace>) => void
export type Run = (kind:'import'|'train'|'generate'|'export', data:Dict, name?:string) => void
export type Context = {ws:Workspace, set:Change, run:Run, busy:boolean}
export const architectures = {
  native:'forge-pixel-v1', ddpm:'unet2d-ddpm-v1', unet:'forge-unet-v1', dit:'forge-dit-v1',
}
export const scalable = (kind?:string)=>kind===architectures.unet || kind===architectures.dit
export function architectureTitle(kind?:string) {
  return kind===architectures.ddpm?'DDPM U-Net':kind===architectures.unet?'U-Net':kind===architectures.dit?'DiT':'Forge Pixel'
}

export const structure = {
  architecture:architectures.native, objective:'diffusion', depth:2, levels:2, heads:4, patch:4, mlp_ratio:4,
  text_encoder:'transformer', text_width:32, text_heads:4, text_depth:2, context:96,
  bridge:'projection', bridge_width:64, bridge_grid:4, cross_heads:4, cross_full:true, encoder:null,
  vae:false, latent_channels:4, vae_width:16, vae_levels:2, vae_depth:1,
}
export const training = {
  freeze_text:false,freeze_vae:false,freeze_bridge:false,backbone_mode:'all',
  lr_text:null,lr_bridge:null,lr_vae:null,encoder_id:null,encoder_sha256:null,
  vae_steps:0,vae_weight:1,vae_kl:.0001,caption_dropout:.12,validation_percent:10,validation_examples:32,
  snapshot_step:0,sample_steps:12,
}

export const defaults = {
  ...structure,...training,
  mode:'scratch', base:null, width:32, height:24, hidden:128, steps:180, batch_size:8, accumulation:1, lr:.002,
  precision:'fp32', optimizer:'adamw', schedule:'cosine', rank:4, preview_every:30, save_every:50,
  prompt:'', seed:42, threads:2, device:'cpu', checkpointing:false,
}
export function newArchitecture(architecture:string,captioned=true):Dict {
  if(architecture===architectures.native)return {...defaults}
  const dit=architecture===architectures.dit
  return {...defaults,architecture,objective:'flow',width:32,height:32,hidden:dit?64:32,depth:dit?3:1,
    text_encoder:captioned?'transformer':'none',bridge:'attention',batch_size:4,steps:120,
    preview_every:30,save_every:60,lr:.001}
}

export function transfer(model:Item,mode:string):Dict {
  const c=model.meta.config
  const ddpm=c.architecture===architectures.ddpm
  const attach=mode==='condition'
  return {...structure,...training,...Object.fromEntries(Object.entries(c).filter(([k])=>k in structure)),
    mode,base:model.id,width:c.width,height:c.height,hidden:c.hidden || defaults.hidden,
    lr:ddpm ? .0001 : .001,steps:ddpm?20:80,batch_size:ddpm?1:4,save_every:ddpm?10:40,preview_every:ddpm?10:20,
    ...(attach?{text_encoder:'transformer',bridge:'attention',backbone_mode:'frozen',
      freeze_vae:true,freeze_text:true,lr_bridge:.003}:{}),
    ...(c.text_encoder==='external'?{freeze_text:true}:{}),
  }
}
export const sampleDefaults = {
  model:'', adapter:null, adapter_scale:1, device:'cpu', seed:42, steps:24, mode:'text', prompt:'', negative:'',
  guidance:1.15, strength:.55, width:512, height:384, algorithm:'ddim', source:null, mask:[],
}
export function attachModel(model:Item, existing:Dict = sampleDefaults) {
  const ddpm = model.meta.architecture === architectures.ddpm
  const c=model.meta.config
  const custom=scalable(c.architecture)
  const flow=c.objective==='flow'
  const factor=Math.max(1,Math.floor(512/Math.max(c.width,c.height)))
  const same=existing.model===(model.meta.adapter?model.meta.base:model.id)
  return {...existing, model:model.meta.adapter ? model.meta.base : model.id,
    adapter:model.meta.adapter ? model.id : null,
    algorithm:flow ? existing.algorithm==='heun'?'heun':'euler' : existing.algorithm==='ancestral'?'ancestral':'ddim',
    ...(!same ? {width:c.width*factor,height:c.height*factor,steps:ddpm?100:custom?32:24}:{}),
    ...(ddpm || c.text_encoder==='none' ? {prompt:'',negative:''}:{}),
  }
}

export function initialWorkspace(target:string, state:StudioState):Workspace {
  const {items, jobs} = state
  const job = jobs.find(j=>j.id===target && j.kind.startsWith('imaging_'))
  const item = items.find(it=>it.id===(job?.result.item_id || target))
  const encoder = item?.kind==='imaging_encoder'?item:undefined
  const model = item?.kind === 'imaging_model' ? item :
    target === 'lora' ? items.find(it=>it.kind==='imaging_model' && !it.meta.adapter &&
      it.meta.dataset && it.meta.architecture===architectures.native) :
    items.find(it=>it.id===item?.meta.model && it.kind==='imaging_model')
  const training = job?.kind==='imaging_train' ? job : jobs.find(j=>j.id===model?.meta.job_id && j.kind==='imaging_train')
  const dataset = items.find(it=>it.kind==='imaging_dataset' &&
    (it.id===item?.id || it.id===training?.params.dataset || it.id===model?.meta.dataset ||
      encoder && it.meta.captioned))
  const isPending = job && job.kind !== 'imaging_train' && job.status !== 'completed'
  let train:Dict = {...defaults}
  if(encoder)train={...newArchitecture(architectures.dit),text_encoder:'external',encoder_id:encoder.id,
    encoder:encoder.meta.spec,encoder_sha256:encoder.meta.spec.sha256,freeze_text:true}
  if (training) for (const key of Object.keys(defaults)) train[key] = training.params[key] ?? train[key]
  let options:Dict = model ? attachModel(model,{...sampleDefaults,prompt:train.prompt}) : {...sampleDefaults}
  if (target === 'lora' && model) train = {...train, ...transfer(model,'lora')}
  if (job?.kind==='imaging_generate') options = {...options, model:job.params.model, adapter:job.params.adapter}
  return {
    name:job?.name || item?.name || (target==='lora' ? 'Пейзажи · LoRA' :
      target==='demo' ? 'Цветные пейзажи' : 'Новый генератор'),
    step:encoder && dataset ? 2 : target==='lora' ? (model && dataset ? 2 : 1) : job?.kind==='imaging_train' ? 3 :
      model || job?.kind==='imaging_generate' ? 4 : 1,
    dataset:dataset?.id || '', selection:'', train, options, job:target==='lora' || model?.meta.snapshot ? '':training?.id || '',
    result:item?.kind==='imaging_result' ? item.id : '', pending:isPending ? job.id : '',
    exportJob:job?.kind==='imaging_export'?job.id:'', preset:'balanced', changes:{}, page:0, index:0, group:'',
  }
}

export function openItem(item:Item, ws:Workspace, job?:Job):Partial<Workspace> {
  if (item.kind==='imaging_dataset') return {
    dataset:item.id, changes:{}, page:0, group:'', index:0, step:1, pending:'', job:'', result:'',
  }
  if (item.kind==='imaging_model') return {
    options:attachModel(item, ws.options), step:4, pending:'', result:'',
  }
  if (item.kind==='imaging_result') return {result:item.id, step:4, pending:''}
  return {pending:'', exportJob:job?.id || ''}
}
