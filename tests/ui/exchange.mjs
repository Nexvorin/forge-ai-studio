import assert from 'node:assert/strict'
import { session } from './text-fixtures.mjs'

await session('exchange',async ({main,open,button,input,dialog,shot,stamp,page}) => {
  await open('Мои модели')
  await main.locator('.record-entry').filter({hasText:/^Декодер \d{6,7}/}).first().click()
  await button('Экспорт').click()
  await input('Название экспорта',dialog).fill('INT8 ' + stamp)
  await input('Точность весов',dialog).selectOption('int4')
  await dialog.getByText(/INT4 может заметно/).waitFor()
  await input('Точность весов',dialog).selectOption('int8')
  const final = page.waitForResponse(async response => {
    if (!response.url().endsWith('/api/state')) return false
    const state = await response.json()
    return state.items.some(item => item.name === 'INT8 ' + stamp)
  },{timeout:45000})
  await button('Экспортировать',dialog).click()
  const done = await (await final).json()
  await main.getByText('Степень сжатия',{exact:true}).waitFor()
  await shot('quantized')
  const result = done.items.find(item => item.name === 'INT8 ' + stamp)
  assert.ok(result.meta.verified && result.meta.packed_bytes > 0)
  await button('Импорт').click()
  await input('Путь к папке',dialog).fill(result.path)
  await input('Название модели',dialog).fill('Из архива ' + stamp)
  await button('Импортировать',dialog).click()
  await main.locator('.record-entry').filter({hasText:'Из архива ' + stamp}).first().click({timeout:45000})
  await shot('imported')
})
