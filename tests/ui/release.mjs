// Only the private --qa package has the Node inspector required by Playwright.
// Check the production-profile shell separately via desktop/window_probe.py.
// Usage: node tests/ui/release.mjs build-XXXXXXXX ru
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { lstat, readFile, realpath } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as wait } from 'node:timers/promises'
import { build, fresh, root, studio } from './desktop-harness.mjs'

const archive=process.argv[2]
const language=process.argv[3]||'ru'
assert.match(archive,/^build-[a-z0-9_]{8}$/)
assert.ok(['ru','en'].includes(language))
const directory=path.join(build,'packaging',archive,'verified')
const exe=path.join(directory,'Forge AI Studio.exe')
const mark=path.join(directory,'.forge-build')
for(const file of [directory,exe,mark,path.join(directory,'resources','app.asar')]){
  assert.equal(await realpath(file),file)
  const info=await lstat(file)
  assert.ok(file===directory ? info.isDirectory() : info.isFile() && info.nlink===1)
}
assert.equal(await readFile(mark,'utf8'),'forge-ai-studio/0.3.0')
const code=[
  'import sys',
  'from pathlib import Path',
  'sys.path.insert(0,sys.argv[1])',
  'from verify_setup import verified_application',
  'assert verified_application(Path(sys.argv[2]))[1]=="qa"',
].join('\n')
const check=spawnSync(path.join(build,'venv','Scripts','python.exe'),
  ['-I','-B','-c',code,path.join(root,'desktop'),path.dirname(directory)],
  {cwd:root,windowsHide:true,shell:false,timeout:60000})
assert.equal(check.status,0,'Use a complete, verified private QA package')
const base=await fresh('release-'+language+'-',language)
const {app,page,api,marker,errors,shot,size,settle,go,close,ready,firstRender}=await studio(base,{exe,checkBoot:true})
console.log('Release test',path.basename(base),language,'first render',firstRender,'ready',ready)
async function run(kind,params) {
  const {id}=await api('submit',{name:'Reforge '+kind,kind,params})
  const start=Date.now()
  do{
    const j=await api('job',{id})
    assert.equal(j.kind,kind)
    assert.equal(j.device,'cpu')
    if(j.status==='completed'){
      assert.ok(j.result.item_id)
      console.log(kind,Date.now()-start,'ms')
      return j.result
    }
    assert.ok(!['failed','interrupted','paused','stopped','cancelled'].includes(j.status),kind+' failed with status '+j.status)
    await wait(250)
  }while(Date.now()-start<60000)
  throw Error('Timed out '+kind)
}
try{
  assert.ok(await app.evaluate(({app})=>app.isPackaged && app.getVersion()==='0.3.0'))
  assert.equal((await api('state')).version,'0.3.0')
  const lang=()=>page.evaluate(()=>document.documentElement.lang)
  if(await lang()!==language){
    await page.locator('button.locale:visible').click()
    await page.waitForFunction(l=>document.documentElement.lang===l,language)
  }
  assert.equal(await lang(),language)
  await size(1440,940)
  const demo=await api('demo_info',{language})
  assert.equal(demo.count,192)
  assert.ok(path.relative(directory,demo.path).startsWith('resources'+path.sep))
  assert.equal((await api('vision_example',{task:'classification'})).images.length,2)
  assert.ok((await api('imaging_demo')).images.length>=2)
  await shot('home')
  await marker('topic-language').click()
  await marker('language-start').click()
  await marker('language-chat').waitFor({timeout:95000})
  const text=(await api('state')).jobs.find(j=>j.kind==='train')
  assert.ok(text && text.status==='completed' && text.device==='cpu')
  assert.equal(text.result.step,300)
  console.log('Language steps and tokens',text.result.step,text.result.tokens)
  const photos=await run('vision_import',{demo:true,task:'classification',language})
  const vision=await run('vision_train',{dataset:photos.item_id,train:{device:'cpu',threads:2,epochs:1,size:64,batch_size:8}})
  assert.ok(vision.item_id)
  const pictures=await run('imaging_import',{source:'demo',language})
  const baseModel=await run('imaging_train',{dataset:pictures.item_id,device:'cpu',architecture:'forge-dit-v1',
    objective:'flow',width:16,height:16,hidden:16,depth:1,levels:2,heads:2,text_width:16,text_heads:2,
    text_depth:1,context:24,bridge_width:16,steps:4,batch_size:2,threads:2,preview_every:2,
    save_every:2,sample_steps:3,validation_percent:20,validation_examples:2,checkpointing:true})
  const sample={prompt:language==='en'?'mountains':'горы',steps:4,seed:18,width:32,height:32,algorithm:'heun',device:'cpu'}
  const original=await run('imaging_generate',{model:baseModel.item_id,...sample})
  const bundle=await run('imaging_export',{item:baseModel.item_id})
  const reloaded=await run('imaging_import',{source:'model',path:bundle.path})
  const repeat=await run('imaging_generate',{model:reloaded.item_id,...sample})
  const state=await api('state')
  const pixels=result=>state.items.find(i=>i.id===result.item_id).meta.digest
  assert.match(pixels(original),/^[a-f0-9]{64}$/)
  assert.equal(pixels(original),pixels(repeat))
  assert.ok(state.jobs.every(j=>j.status==='completed'))
  await go('projects')
  await settle()
  await shot('projects')
  console.log('Packaged CPU jobs',state.jobs.length,'identical round trip',pixels(repeat))
}catch(err){
  await shot('failed').catch(()=>{})
  console.log('Issues',errors)
  throw err
}finally{await close()}
assert.deepEqual(errors,[])
