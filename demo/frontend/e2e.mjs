import { chromium } from 'playwright'
import assert from 'node:assert/strict'
import fs from 'node:fs/promises'
import path from 'node:path'

const base=process.env.ARENA_URL||'http://127.0.0.1:8000'
for(let i=0;i<60;i++) {
  try {if((await fetch(`${base}/api/health`,{signal:AbortSignal.timeout(1000)})).ok)break} catch {}
  await new Promise(r=>setTimeout(r,500))
}
const dir=process.env.ARENA_SCREENSHOT_DIR
if(dir)await fs.mkdir(dir,{recursive:true})
const browser=await chromium.launch()
const page=await browser.newPage({viewport:{width:1366,height:900},reducedMotion:'reduce'})
const errors=[], external=[]
page.on('pageerror',e=>errors.push(e.message))
page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
page.on('request',r=>{if(new URL(r.url()).origin!==new URL(base).origin)external.push(r.url())})
async function shot(name){await page.evaluate(async()=>{await document.fonts.ready;window.scrollTo(0,0)});if(dir)await page.screenshot({path:path.join(dir,name+'.png'),fullPage:true})}
async function overflow(){assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false)}
async function predict(){
  const response=page.waitForResponse(r=>r.url().endsWith('/api/predict'))
  await page.getByRole('button',{name:'Dự đoán token tiếp theo',exact:true}).click()
  const r=await response;assert.equal(r.status(),200)
  const data=await r.json()
  await page.locator('main > section:not([hidden]) .prediction-card').first().waitFor()
  assert.equal(await page.locator('main > section:not([hidden]) .winner strong').count(),data.predictions.length)
  for(let i=0;i<data.predictions.length;i++)assert.equal(await page.locator('main > section:not([hidden]) .winner strong').nth(i).innerText(),data.predictions[i].winner.token)
  return data
}
try {
  await page.goto(base)
  await page.getByRole('heading',{name:'Chất lượng dự đoán trên tập test'}).waitFor()
  await overflow();await shot('comparison-architecture')
  assert.equal(await page.getByText(/điểm của bạn|lượt chơi|trò chơi/i).count(),0)
  await page.getByRole('button',{name:'Chạy so sánh',exact:true}).click()
  await page.locator('.example-result-heading').waitFor()
  assert.equal(await page.locator('.prediction-card').count(),3)
  await shot('architecture-live')
  await page.getByRole('tab',{name:/Độ dài ngữ cảnh/}).click()
  await page.getByRole('heading',{name:'Giữ nguyên Transformer word128'}).waitFor()
  await page.getByRole('button',{name:'Chạy so sánh',exact:true}).click()
  await page.locator('.context-chart').waitFor()
  await page.getByRole('button',{name:'8 token',exact:true}).click()
  assert.match(await page.locator('.input-meta').innerText(),/8\/128 token/)
  await page.getByRole('button',{name:'128 token',exact:true}).click()
  await shot('comparison-context')
  await page.getByRole('tab',{name:/Tokenization/}).click()
  await page.locator('.token-chip.unknown').first().click()
  assert.match(await page.locator('.token-inspector').innerText(),/Boulter/)
  await shot('comparison-tokenization')
  await page.getByRole('button',{name:'Dự đoán',exact:true}).click()
  // The new default mode generates a continuation measured in words, not tokens.
  assert.equal(await page.getByLabel('Kiểu đầu ra',{exact:true}).inputValue(),'continuation')
  await page.getByRole('button',{name:'10 từ',exact:true}).click()
  assert.equal(await page.locator('#max-words').inputValue(),'10')
  await page.locator('#max-words').fill('7')
  const generatedResponse=page.waitForResponse(r=>r.url().endsWith('/api/generate'))
  await page.getByRole('button',{name:'Viết tiếp văn bản',exact:true}).click()
  const started=await (await generatedResponse).json()
  assert.equal(started.max_words,7)
  await page.getByRole('button',{name:'Viết tiếp văn bản',exact:true}).waitFor({state:'visible',timeout:60000})
  const completed=await (await page.request.get(`${base}/api/generate/${started.id}`)).json()
  assert.equal(completed.status,'done')
  for(let i=0;i<completed.outputs.length;i++) {
    assert.ok(completed.outputs[i].words<=7)
    assert.equal(await page.locator('.generated-text').nth(i).textContent(),completed.outputs[i].text)
  }
  await shot('continuation-seven-words')
  const firstCard=page.locator('.generation-card').first()
  const englishBefore=await firstCard.locator('.continuation').textContent()
  const translationResponse=page.waitForResponse(r=>r.url().endsWith('/translate'),{timeout:120000})
  await firstCard.getByRole('button',{name:'Dịch sang tiếng Việt',exact:true}).click()
  const translated=await (await translationResponse).json()
  await firstCard.locator('.translated-text').waitFor({timeout:60000})
  assert.equal(await firstCard.locator('.translated-text').textContent(),translated.translation)
  assert.equal(await firstCard.locator('.continuation').textContent(),englishBefore)
  assert.equal(translated.source_text,englishBefore.trim())
  await shot('english-vietnamese-translation')
  await firstCard.getByRole('button',{name:'Ẩn bản dịch',exact:true}).click()
  assert.equal(await firstCard.locator('.translated-text').count(),0)
  await firstCard.getByRole('button',{name:'Hiện bản dịch tiếng Việt',exact:true}).click()
  assert.equal(await firstCard.locator('.translated-text').textContent(),translated.translation)
  await page.locator('#max-words').fill('0')
  assert.equal(await page.getByRole('button',{name:'Viết tiếp văn bản',exact:true}).isDisabled(),true)
  await page.locator('#max-words').fill('100')
  const cancelledResponse=page.waitForResponse(r=>r.url().endsWith('/api/generate'))
  await page.getByRole('button',{name:'Viết tiếp văn bản',exact:true}).click()
  const toCancel=await (await cancelledResponse).json()
  await page.getByRole('button',{name:'Dừng viết tiếp',exact:true}).click()
  await page.getByRole('button',{name:'Viết tiếp văn bản',exact:true}).waitFor({state:'visible',timeout:30000})
  const cancelled=await (await page.request.get(`${base}/api/generate/${toCancel.id}`)).json()
  assert.equal(cancelled.status,'cancelled')
  // Leaving the prediction tab must cancel real server computation too.
  const leavingResponse=page.waitForResponse(r=>r.url().endsWith('/api/generate'))
  await page.getByRole('button',{name:'Viết tiếp văn bản',exact:true}).click()
  const leaving=await (await leavingResponse).json()
  await page.getByRole('button',{name:'So sánh',exact:true}).click()
  for(let i=0;i<100;i++) {
    const j=await (await page.request.get(`${base}/api/generate/${leaving.id}`)).json()
    if(j.status==='cancelled')break
    await page.waitForTimeout(50)
  }
  assert.equal((await (await page.request.get(`${base}/api/generate/${leaving.id}`)).json()).status,'cancelled')
  await page.getByRole('button',{name:'Dự đoán',exact:true}).click()
  await page.getByLabel('Kiểu đầu ra',{exact:true}).selectOption('token')
  const data=await predict()
  assert.equal(data.predictions.length,3)
  await shot('prediction-three-models')
  await page.locator('#predict-text').fill('The history of the world is closely related to music and language. '.repeat(18))
  await page.getByLabel('Nhóm mô hình',{exact:true}).selectOption('context')
  const context=await predict()
  assert.deepEqual(context.predictions.map(p=>p.input_tokens),[32,64,128])
  await page.getByLabel('Nhóm mô hình',{exact:true}).selectOption('tokenization')
  await page.locator('#predict-text').fill('Robert Boulter and Ben Whishaw appeared in the television series')
  const bpe=await predict();assert.equal(bpe.predictions[1].kind,'bpe')
  await shot('prediction-word-bpe')
  await page.getByLabel('Nhóm mô hình',{exact:true}).selectOption('single')
  await page.getByLabel('Mô hình cụ thể',{exact:true}).selectOption('transformer_subword_c128')
  const response=page.waitForResponse(r=>r.url().endsWith('/api/predict'))
  await page.locator('#predict-text').press('Control+Enter')
  assert.equal((await response).status(),200)
  await page.getByRole('button',{name:'Dự đoán token tiếp theo',exact:true}).waitFor({state:'visible'})
  await page.locator('.prediction-grid.single .input-details summary').click()
  await page.locator('.prediction-grid.single .input-pieces').waitFor()
  for(const size of [{width:1366,height:768},{width:1280,height:720},{width:768,height:1024},{width:390,height:844}]) {
    await page.setViewportSize(size);await overflow();await shot(`prediction-${size.width}`)
  }
  await page.getByRole('button',{name:'So sánh',exact:true}).click()
  await overflow();await shot('comparison-mobile')
  await page.getByRole('tab',{name:/Kiến trúc/}).click();await overflow()
  await page.getByRole('button',{name:'Toàn màn hình'}).click()
  await page.waitForFunction(()=>Boolean(document.fullscreenElement))
  await page.getByRole('button',{name:'Toàn màn hình'}).click()
  assert.deepEqual(errors,[]);assert.deepEqual(external,[])
  console.log('PASS: local English-to-Vietnamese translation, source unchanged, hide/show, adjustable word count, real continuations, stop/tab cancellation, original comparisons, all 6 checkpoints, keyboard/fullscreen and responsive local-only assets.')
}finally{await browser.close()}
