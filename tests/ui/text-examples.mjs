// Train independent CPU models on the two bundled locales, try a held-out
// question in the real renderer and score every held-out prompt exactly once.
import assert from 'node:assert/strict'
import { cp, realpath, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { build, fresh, root, studio } from './desktop-harness.mjs'

const source = process.argv[2]
assert.ok(!source || /^build-[a-f0-9]{32}$/.test(source))
const dist = path.join(source ? path.join(build,'vision-test',source) : path.join(root,'frontend'),'dist')
assert.equal(await realpath(dist),dist)
for (const language of ['ru','en']) {
  const base = await fresh('routes-'+language+'-',language)
  console.log('Bundled CPU example',path.basename(base))
  const fixture = path.join(base,'dist')
  await cp(dist,fixture,{recursive:true,force:false,errorOnExist:true})
  const { page, marker, api, size, shot, close, errors } = await studio(base,{fixture})
  try {
    await size(1672,941)
    if (await page.evaluate(()=>document.documentElement.lang)!==language) {
      await page.locator('button.locale:visible').click()
      await page.waitForFunction(lang=>document.documentElement.lang===lang,language)
    }
    const example = await api('demo_info',{language})
    assert.equal(example.count,192)
    assert.equal(path.basename(example.path),'routes-'+language+'.jsonl')
    await marker('topic-language').click()
    await page.locator('.starter h2').filter({hasText:example.name}).waitFor()
    await shot('starter')
    await marker('language-start').click()
    await marker('language-chat').waitFor({timeout:90000})
    const state = await api('state')
    const selected = state.jobs.find(j=>j.kind==='train')
    assert.ok(selected && selected.status==='completed' && selected.device==='cpu')
    const job = await api('job',{id:selected.id})
    assert.equal(job.params.train.steps,300)
    assert.ok(job.result.step>0 && job.result.tokens>0)
    const model = state.items.find(i=>i.id===job.result.item_id)
    const dataset = job.params.sources[0].id
    const tokenizer = state.items.find(i=>i.id===job.params.tokenizer)
    const splits = {}
    const prompts = new Set()
    const cases = []
    for (const split of ['train','val','test']) {
      const rows = await api('documents',{dataset,filters:{split},limit:250})
      splits[split] = rows.total
      assert.ok(rows.total>0 && rows.total===rows.items.length)
      for (const item of rows.items) {
        const [q,a] = item.messages
        assert.equal(q.role,'user')
        assert.equal(a.role,'assistant')
        assert.ok(!prompts.has(q.content))
        prompts.add(q.content)
        if (split==='test') cases.push({prompt:q.content,expected:a.content,category:example.name})
      }
    }
    assert.equal(prompts.size,example.count)
    await shot('training')
    await marker('language-chat').click()
    const draft = page.locator('.composer textarea')
    await draft.waitFor()
    assert.equal(await draft.inputValue(),cases[0].prompt)
    await draft.press('Enter')
    const answer = page.locator('.message.answer .message-content')
    await answer.first().waitFor({timeout:45000})
    await page.locator('.starter-answer summary').click()
    const expected = await page.locator('.starter-answer span').first().innerText()
    assert.equal(expected.trim(),cases[0].expected.trim())
    const actual = (await answer.first().innerText()).trim()
    const first = actual===expected.trim()
    assert.equal(await page.locator('.starter-answer .positive').count(),first?1:0)
    const saved = (await api('state')).chats[0]
    assert.equal(saved.name,cases[0].prompt.trim().slice(0,60))
    if (language==='en') assert.doesNotMatch(await page.locator('.answer-summary summary').first().innerText(),/\b1 tokens\b/)
    await page.locator('.toast').first().waitFor({state:'hidden',timeout:12000})
    await shot('held-out')
    const suite = await api('suite',{name:example.name,cases})
    const request = await api('submit',{kind:'evaluate',name:example.name,params:{
      suite:suite.id,model:model.id,checkpoint:'last',
      options:{device:'cpu',threads:1,temperature:0,max_tokens:12,seed:42},
    }})
    let checked = request
    for (let i=0;i<200 && ['running','queued'].includes(checked.status);i++) {
      await delay(240)
      checked = await api('job',{id:request.id})
    }
    assert.equal(checked.status,'completed')
    assert.equal(checked.device,'cpu')
    assert.equal(checked.result.total,splits.test)
    assert.equal(checked.result.checked,splits.test)
    assert.equal(checked.result.cases[0].text.trim(),actual)
    const correct = checked.result.cases.filter(row=>row.exact).length
    assert.equal(checked.result.exact,correct/splits.test)
    const { metrics, tokens, step } = job.result
    const report = {language,splits,parameters:model.meta.parameters,context:model.meta.config.context,
      vocab:tokenizer.meta.vocab_size,step,tokens,supervised:metrics.supervised_tokens,threads:job.params.train.threads,
      loss:metrics.loss,validation:metrics.val_loss,elapsed:metrics.elapsed,first:{...cases[0],actual},correct}
    await writeFile(path.join(base,'metrics.json'),JSON.stringify(report,null,2))
    assert.deepEqual(errors,[])
    console.log('PASS',report)
  } catch (error) {
    await shot('failure').catch(()=>{})
    const summary = String(error.message).split('\n').slice(0,5).join(' ').replace(/([a-z]:[\\/]|Bearer |\btoken\b).*/i,'[masked]')
    console.error(language,'FAIL',summary.slice(0,420),errors)
    process.exitCode = 1
  } finally {
    await close()
  }
}
