// Use only the dedicated synthetic 0.2 fixture under build/reforge/compat.
import assert from 'node:assert/strict'
import { readFile, readdir, realpath, stat } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import path from 'node:path'
import { build, fresh, studio } from './desktop-harness.mjs'
const name=process.argv[2]||''
assert.match(name,/^migration-[a-f0-9]{8}$/)
const source=path.join(build,'compat',name,'private','library')
assert.equal(await realpath(source),source)
assert.ok((await stat(path.join(source,'..','..','.forge-fixture'))).isFile())
async function visit(folder){
  let files=[]
  for(const entry of await readdir(folder,{withFileTypes:true})){
    const target=path.join(folder,entry.name)
    if(entry.isDirectory())files=files.concat(await visit(target))
    else{
      assert.ok(entry.isFile())
      const s=await stat(target)
      files.push([target,s.mtimeMs,createHash('sha256').update(await readFile(target)).digest('hex')])
    }
  }
  return files
}
const before=await visit(source)
const base=await fresh('migrate-')
console.log('Migration',path.basename(base))
const destination=path.join(base,'library-Reforge')
const storage=async ui=>{
  await ui.go('settings')
  await ui.page.locator('.system-tools').getByText('Хранилище').click()
  await ui.page.locator('main .storage h1').waitFor()
}
for(let n=0;n<3;n++){
  const ui=await studio(base)
  const {size,api,page,shot,errors,close}=ui
  const button=(name,area=page)=>area.getByRole('button',{name,exact:true})
  const modal=page.locator('dialog[open]')
  try{
    await size(1440,900)
    const start=await api('state')
    assert.equal(start.root,n===1?destination:path.join(base,'library'))
    if(n===0){
      await storage(ui)
      await button('Импорт библиотеки').click()
      await modal.getByRole('textbox').first().fill(source)
      await button('Проверить место и связи',modal).click()
      await modal.getByText('Будут на паузе').waitFor()
      assert.equal(await button('Скопировать и открыть',modal).isEnabled(),false)
      await shot('migration-plan')
      await modal.getByRole('checkbox').last().check()
      await button('Скопировать и открыть',modal).click()
      await page.getByText(/^Библиотека переключена · 35 файлов/).waitFor()
      const current=await api('state')
      assert.equal(current.root,destination)
      assert.equal(current.jobs.filter(j=>j.status==='paused').length,2)
      assert.equal(current.items.length,4)
      await ui.go('projects')
      await page.getByText('Forge 0.2 · train',{exact:true}).first().waitFor()
      await shot('old-projects')
    }else if(n===1){
      assert.equal(start.jobs.filter(j=>j.status==='paused').length,2)
      await storage(ui)
      await button('Вернуться к библиотеке').click()
      await button('Открыть библиотеку',modal).click()
      await page.getByText('Библиотека пока пуста',{exact:true}).waitFor()
      assert.equal((await api('state')).items.length,0)
    }else assert.equal(start.items.length,0)
    console.log('Start',n+1,'ready',ui.ready,'ms','jobs',start.jobs.length)
  }catch(e){await shot('failed').catch(()=>{});throw e}
  finally{await close();console.log('Observed',errors)}
  assert.deepEqual(errors,[])
}
assert.deepEqual(await visit(source),before)
console.log('Reopen, rollback and file comparison passed',before.length)
