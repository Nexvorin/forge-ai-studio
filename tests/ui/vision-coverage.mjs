// Called from vision.mjs --coverage, with its own local profile, CPU-only service and generated fixtures.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync, readdirSync } from 'node:fs'
import path from 'node:path'

async function api(page, action, body) {
  return page.evaluate(async({action,body})=>{
    const result=await fetch('/api/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
    if(!result.ok)throw Error('Request '+action+' failed: HTTP '+result.status)
    return result.json()
  },{action,body})
}

async function submitted(page, invoke) {
  const [response]=await Promise.all([
    page.waitForResponse(r=>new URL(r.url()).pathname==='/api/submit'),invoke()
  ])
  assert.equal(response.status(),200)
  const {id}=await response.json()
  assert.ok(id)
  return async()=>{
    const stop=Date.now()+90000
    let job=await api(page,'job',{id})
    while(!['completed','failed','stopped','paused','cancelled'].includes(job.status) && Date.now()<stop) {
      await new Promise(resolve=>setTimeout(resolve,200))
      job=await api(page,'job',{id})
    }
    assert.equal(job.device,'cpu')
    assert.equal(job.status,'completed',job.error||'Incomplete '+job.kind)
    return job.result
  }
}

// Deliver native Chromium files, retaining the unmodified preload's File → local path conversion.
async function drop(page, target, files) {
  await target.scrollIntoViewIfNeeded()
  const box=await target.boundingBox()
  assert.ok(box)
  const x=box.x+box.width*.5
  const y=Math.min(box.y+box.height*.5,page.viewportSize().height-90)
  assert.ok(y>box.y && y>0,'Drop target outside viewport')
  const session=await page.context().newCDPSession(page)
  try {
    const data={items:[],files,dragOperationsMask:1}
    for(const type of ['dragEnter','dragOver','drop']) {
      await session.send('Input.dispatchDragEvent',{type,x,y,data})
    }
  } finally {await session.detach()}
}

function sources(folder) {
  return readdirSync(folder).flatMap(dir=>readdirSync(path.join(folder,dir))
    .map(name=>createHash('sha256').update(readFileSync(path.join(folder,dir,name))).digest('hex')))
}

export async function coverage(run) {
  const {page,env,root,suite,runtime,marker,inspect,step}=run
  const btn=name=>page.getByRole('button',{name,exact:true})
  const field=label=>page.locator('.vision').getByLabel(label)
  const folder=path.join(suite,'Цвета')
  execFileSync(path.join(runtime,'Scripts/python.exe'),['-B','-c',[
    'import runpy,sys',
    'from pathlib import Path',
    "runpy.run_path('tests/test_vision.py')['color_dataset'](Path(sys.argv[1]))",
  ].join('\n'),folder],{cwd:root,env,windowsHide:true,stdio:'ignore',timeout:45000})
  const before=sources(folder)
  assert.equal(before.length,34)
  const files=[path.join(folder,'Бирюзовый','00.png'),path.join(folder,'Коралловый','01.jpg')]
  step('drop two photos')
  await marker('topic-vision').click()
  await page.locator('.v-drop').waitFor()
  await marker('mode').locator('button').last().click()
  await drop(page,page.locator('.v-drop'),files)
  await page.getByText('Выбрано · 2',{exact:true}).waitFor({timeout:5000})
  await btn('Сбросить выбор').click()
  step('drop folder and validate')
  await drop(page,page.locator('.v-drop'),[folder])
  assert.equal(await field('Путь к данным').inputValue(),folder)
  await field('Название').fill('Цвета')
  await field('Тест, %').fill('20')
  await field('Проверка, %').fill('20')
  await field('Начальное число').fill('42')
  const imported=await submitted(page,()=>marker('vision-import').click())
  await page.locator('.v-gallery img').nth(7).waitFor({timeout:90000})
  assert.equal((await imported()).count,31)
  const classes=['Бирюзовый','Коралловый','Лиловый']
  assert.deepEqual(await page.locator('.v-class-list .split span').allInnerTexts(),classes)
  assert.deepEqual(await page.locator('.v-class-list .split strong').allInnerTexts(),['18','8','5'])
  const splits=(await page.locator('.v-counts b').allInnerTexts()).map(Number)
  assert.equal(splits.reduce((a,b)=>a+b),31)
  assert.ok(splits[0]>=18 && splits[1]>=6 && splits[2]>=6)
  step('three classes · splits '+splits.join('/'))
  await page.getByText(/Дубликаты · 1 · Похожие кадры · 1 · Повреждено · 2/).waitFor()
  await page.getByText(/Одинаковое изображение встречалось/).waitFor()
  await page.getByText(/В классах разное число примеров/).waitFor()
  await page.getByText('Примеры файлов',{exact:true}).click()
  for(const name of ['битый.jpg','анимация.gif'])await page.getByText(name,{exact:true}).waitFor()
  await inspect('colors-import')
  step('undo and redo classification labels')
  await marker('vision-editor').click()
  const active=page.locator('.v-editor .v-labels .v-chip[aria-pressed=true]')
  await active.waitFor()
  assert.ok((await active.innerText()).includes(classes[0]))
  await page.keyboard.press('1')
  assert.equal(await marker('vision-save').isDisabled(),true,'Selecting the same class must not add an undo step')
  await page.keyboard.press('2')
  assert.ok((await active.innerText()).includes(classes[1]))
  await page.keyboard.press('Control+z')
  assert.ok((await active.innerText()).includes(classes[0]))
  await page.keyboard.press('Control+y')
  assert.ok((await active.innerText()).includes(classes[1]))
  await page.keyboard.press('Control+z')
  assert.equal(await marker('vision-save').isDisabled(),true)
  await page.keyboard.press('Escape')
  await page.locator('.v-editor').waitFor({state:'detached'})
  await page.locator('.v-source-grid [data-learn="step-2"]').click()

  step('preview and train')
  const images=page.locator('.v-augment img')
  await images.nth(1).waitFor()
  const original=await images.first().getAttribute('src')
  const variant=await images.nth(1).getAttribute('src')
  assert.ok(original && variant && original!==variant)
  await page.locator('[title="Другой вариант"]').click()
  const changed=src=>page.waitForFunction(src=>document.querySelectorAll('.v-augment img')[1]?.src!==src,src,{timeout:5000})
  await changed(variant)
  const second=await images.nth(1).getAttribute('src')
  for(const label of ['Яркость','Контраст','Насыщенность'])await field(label).press('ArrowRight')
  await changed(second)
  assert.ok(await images.first().getAttribute('src')===original,'Augmentation modified the original')
  await field('Эпохи').fill('3')
  await field('Размер батча').fill('4')
  await field('Потоки CPU').fill('1')
  await field('Разрешение входа').selectOption('32')
  await inspect('colors-augmentation')
  const trained=await submitted(page,()=>marker('vision-start').click())
  await page.locator('[data-learn=vision-test]:enabled').waitFor({timeout:90000})
  assert.ok((await trained()).item_id)
  await marker('vision-test').click()
  step('metrics matrix and readings')
  const tested=await submitted(page,()=>btn('Проверить тестовую выборку').click())
  const cells=page.locator('.v-test-area .v-confusion tbody td')
  await cells.nth(8).waitFor({timeout:90000})
  const {metrics}=await tested()
  assert.deepEqual((await cells.allInnerTexts()).map(Number),metrics.confusion.flat())
  assert.equal(metrics.evaluated,splits[2])
  assert.equal(metrics.confusion.flat().reduce((a,b)=>a+b),splits[2])
  assert.deepEqual(await page.locator('.v-test-area .v-confusion tbody th').allInnerTexts(),classes)
  assert.deepEqual((await page.locator('.v-test-area .v-odds .split strong:first-child').allInnerTexts()).sort(),classes)
  for(const name of ['Accuracy','Precision','Recall','F1']) {
    const row=page.locator('.v-test-area .readings div').filter({has:page.getByText(name,{exact:true})})
    const pct=Number((await row.locator('dd').innerText()).replace(',','.').replace('%',''))
    assert.ok(Math.abs(pct-100*metrics[name.toLowerCase()])<=.051,'Wrong '+name)
  }
  step('held out '+JSON.stringify(metrics.confusion)+' · F1 '+metrics.f1.toFixed(5))
  await cells.last().scrollIntoViewIfNeeded()
  await inspect('colors-metrics')
  const photos=await submitted(page,()=>drop(page,page.locator('.v-test-area'),files))
  const title=page.locator('.v-test-area strong[title]')
  await page.locator('.v-test-area [title="00.png"]').waitFor({timeout:90000})
  const {predictions}=await photos()
  assert.equal(predictions.length,2)
  assert.equal(predictions[0].prediction.probabilities.length,3)
  await page.locator('.v-test-area [title="Вперёд"]').click()
  await page.locator('.v-test-area [title="01.jpg"]').waitFor()
  assert.equal(await title.innerText(),'01.jpg')
  await inspect('colors-photo')
  assert.deepEqual(sources(folder),before)
  const edited=await editor(run)
  await exchange(run,edited)
}

async function editor({page,marker,step,inspect}) {
  step('open object annotation')
  await marker('step-1').click()
  await page.getByRole('button',{name:'Другие данные'}).click()
  await page.getByRole('button',{name:'Учебный пример'}).click()
  await page.locator('.v-tasks button').nth(1).click()
  const imported=await submitted(page,()=>marker('vision-import').click())
  await page.locator('.v-gallery img').nth(7).waitFor({timeout:90000})
  const {item_id:id}=await imported()
  await marker('vision-editor').click()
  const stage=page.locator('.v-stage svg')
  const canvas=page.locator('.v-stage svg > image').first()
  const objects=page.locator('.v-editor-aside section .v-chip')
  const labels=page.locator('.v-editor-aside > div .v-labels .v-chip')
  await stage.waitFor()
  const source=await api(page,'vision_row',{id,index:0})
  const n=source.row.annotations.length
  assert.equal(await objects.count(),n)
  const key=name=>page.keyboard.press(name)
  const pose=()=>stage.evaluate(svg=>{
    const m=new DOMMatrixReadOnly(getComputedStyle(svg).transform)
    return [m.a,m.e,m.f]
  })
  async function gesture(x,y,r,b,button='left') {
    const box=await canvas.boundingBox()
    assert.ok(box)
    await page.mouse.move(box.x+x*box.width,box.y+y*box.height)
    await page.mouse.down({button})
    await page.mouse.move(box.x+r*box.width,box.y+b*box.height,{steps:5})
    await page.mouse.up({button})
  }
  step('zoom, space-drag, wheel, middle drag and reset')
  assert.deepEqual(await pose(),[1,0,0])
  await key('=')
  assert.deepEqual(await pose(),[1.25,0,0])
  await page.keyboard.down('Space')
  await gesture(.43,.48,.5,.5)
  await page.keyboard.up('Space')
  const [zoom,x,y]=await pose()
  assert.ok(zoom===1.25 && x>10 && y>5,'Space must pan instead of drawing')
  assert.equal(await objects.count(),n)
  await key('-')
  assert.deepEqual(await pose(),[1,0,0])
  await canvas.hover()
  await page.mouse.wheel(0,-120)
  await page.waitForFunction(()=>new DOMMatrixReadOnly(getComputedStyle(document.querySelector('.v-stage svg')).transform).a>1)
  await gesture(.58,.52,.51,.5,'middle')
  const [wheel,dx,dy]=await pose()
  assert.ok(wheel>1 && dx<0 && dy<0,'Middle button should pan')
  await key('0')
  assert.deepEqual(await pose(),[1,0,0])
  assert.equal(await objects.count(),n)
  step('add, rename and remove a class')
  const name=page.getByLabel('Новый класс',{exact:true})
  async function add(text) {
    await name.fill(text)
    await page.locator('[title="Добавить класс"]').click()
  }
  await add('Фигура')
  await page.locator('[title="Переименовать"]').last().click()
  const rename=page.getByLabel('Новое имя класса')
  await rename.fill('Образец')
  await rename.press('Enter')
  await add('Временный')
  assert.equal(await labels.count(),4)
  await page.locator('[title="Удалить класс"]').click()
  await page.getByRole('button',{name:'Удалить',exact:true}).click()
  assert.equal(await labels.count(),3)
  assert.ok((await labels.nth(2).innerText()).includes('Образец'))
  await name.fill('B3')
  await name.press('v')
  assert.equal(await name.inputValue(),'B3v')
  await name.fill('')
  // Drawing after using the text field must give the stage keyboard focus again.
  await labels.nth(2).click()
  await key('b')
  await gesture(.15,.16,.30,.34)
  assert.equal(await objects.count(),n+1)
  assert.ok(await stage.evaluate(el=>document.activeElement===el),'Stage did not get focus')
  step('move object, change a vertex, relabel, delete, undo and redo')
  await key('v')
  await gesture(.22,.25,.32,.35)
  const selected=stage.locator('g[data-object="'+n+'"]')
  const vertex=selected.locator('circle[data-vertex="1"]')
  await vertex.waitFor()
  const bounds=await vertex.boundingBox()
  assert.ok(bounds)
  await page.mouse.move(bounds.x+bounds.width/2,bounds.y+bounds.height/2)
  await page.mouse.down()
  const box=await canvas.boundingBox()
  await page.mouse.move(box.x+.55*box.width,box.y+.51*box.height,{steps:5})
  await page.mouse.up()
  await key('2')
  assert.ok((await objects.last().innerText()).includes('Прямоугольник'))
  await key('3')
  assert.ok((await objects.last().innerText()).includes('Образец'))
  await key('Delete')
  assert.equal(await objects.count(),n)
  await key('Control+z')
  assert.equal(await objects.count(),n+1)
  await key('Control+Shift+z')
  assert.equal(await objects.count(),n)
  await key('Control+z')
  assert.equal(await objects.count(),n+1)
  await inspect('colors-editor')
  step('save with Ctrl+S, review geometry and switch between frames')
  const [saved]=await Promise.all([
    page.waitForResponse(r=>new URL(r.url()).pathname==='/api/vision_save'),key('Control+s')
  ])
  assert.equal(saved.status(),200)
  const updated=await api(page,'vision_row',{id,index:0})
  assert.notEqual(updated.meta.revision,source.meta.revision)
  assert.equal(updated.meta.classes[2],'Образец')
  assert.equal(updated.row.annotations.length,n+1)
  const added=updated.row.annotations[n]
  assert.equal(added.kind,'box')
  assert.equal(added.label,2)
  const expected=[.25,.26,.55,.51]
  assert.ok(added.points.flat().every((value,i)=>Math.abs(value-expected[i])<.01),
    'Unexpected geometry after moving the box and vertex')
  await page.locator('.v-editor footer [title="Следующий кадр"]:enabled').waitFor()
  await key('ArrowRight')
  await page.locator('.v-stage svg[aria-label="shape-002.png"]').waitFor({timeout:5000})
  await key('ArrowLeft')
  await page.locator('.v-stage svg[aria-label="shape-001.png"]').waitFor({timeout:5000})
  assert.equal(await objects.count(),n+1)
  assert.ok((await objects.last().innerText()).includes('Образец'))
  await page.keyboard.press('Escape')
  await page.locator('.v-editor').waitFor({state:'detached'})
  return updated.meta
}

async function exchange({page,marker,step,env},meta) {
  const exports=new Map()
  for(const format of ['coco','yolo','masks','forge']) {
    step('export '+format)
    await page.getByLabel('Формат экспорта').selectOption(format)
    const wait=await submitted(page,()=>marker('vision-data-export').click())
    const result=await wait()
    assert.equal(result.format,format)
    assert.equal(path.resolve(result.path),path.resolve(env.FORGE_HOME,'exports',result.item_id))
    const folder=result.path
    const images=readdirSync(path.join(folder,'images')).filter(name=>name.endsWith('.png'))
    assert.equal(images.length,48)
    const text=file=>readFileSync(path.join(folder,file),'utf8')
    assert.deepEqual(text('labels/classes.txt').trim().split('\n'),meta.classes)
    if(format==='coco') {
      const labels=JSON.parse(text('annotations.json'))
      assert.equal(labels.annotations.length,97)
      assert.equal(labels.images.length,48)
    }else if(format==='yolo'){
      const rows=images.flatMap(name=>text('labels/'+name.slice(0,-4)+'.txt').trim().split('\n'))
      assert.equal(rows.length,97)
    }else if(format==='masks'){
      assert.equal(readdirSync(path.join(folder,'labels')).filter(name=>name.endsWith('.png')).length,48)
    }else{
      assert.equal(JSON.parse(text('dataset.json')).rows.length,48)
    }
    exports.set(format,folder)
  }
  for(const [format,folder] of exports) {
    step('import '+format)
    await page.getByRole('button',{name:'Другие данные'}).click()
    await page.getByRole('button',{name:'С компьютера'}).click()
    await page.locator('.v-tasks button').nth(format==='masks'?2:1).click()
    await page.locator('.v-source select').first().selectOption(format)
    await page.getByLabel('Путь к данным').fill(format==='forge'?folder:path.join(folder,'images'))
    if(format!=='forge') {
      await page.locator('.v-source .path-field input').fill(path.join(folder,format==='coco'?'annotations.json':'labels'))
    }
    const imported=await submitted(page,()=>marker('vision-import').click())
    const result=await imported()
    assert.equal(result.count,48)
    await page.locator('.v-gallery img').nth(7).waitFor({timeout:15000})
    const current=(await api(page,'vision_row',{id:result.item_id,index:0})).meta
    assert.deepEqual(current.classes,meta.classes)
    assert.equal(current.reviewed,48)
    assert.equal(current.annotated,48)
    if(format!=='masks')assert.deepEqual(current.counts,meta.counts)
    if(format==='forge')assert.equal(current.revision,meta.revision)
  }
}
