import { useEffect, useRef, useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import { Atom, BarChart3, Check, CircleHelp, Cpu, Expand, Languages, LoaderCircle, Minimize, RefreshCw, ScanText, Search, Square } from 'lucide-react'
import { api } from './api'
import type { Example, Generation, Health, Predicted, Prediction, Report, Row, TokenItem, Tokenized, Translation } from './api'

const architecture = ['cnn_word_c64', 'lstm_word_c64', 'transformer_word_c64']
const contexts = ['transformer_word_c32', 'transformer_word_c64', 'transformer_word_c128']
const tokenModels = ['transformer_word_c128', 'transformer_subword_c128']
const allModels = [...architecture, 'transformer_word_c32', 'transformer_word_c128', 'transformer_subword_c128']
const levels = [8,16,32,64,128]
const colors = ['#96612F','#7357BD','#386F95']
const modelColor = (name: string) => {
  if (/bpe|subword/i.test(name)) return colors[1]
  if (/cnn/i.test(name)) return colors[0]
  if (/lstm/i.test(name)) return colors[1]
  if (/32$/.test(name)) return '#657285'
  if (/128$/.test(name)) return '#397866'
  return colors[2]
}
const tokenColors = [modelColor('transformer_word_c128'), modelColor('transformer_subword_c128')]
const pct = (n: number) => `${(100*n).toLocaleString('vi-VN',{maximumFractionDigits:2})}%`
const number = (n: number | string, digits=2) => typeof n === 'number' ? n.toLocaleString('vi-VN',{maximumFractionDigits:digits}) : n
const accent = (color: string) => ({'--accent':color}) as CSSProperties
const rowColor = (row: Row) => row.tokenizer ? tokenColors[String(row.tokenizer).toLowerCase().includes('bpe')?1:0] : modelColor(String(row.model))
const message = (e: unknown) => e instanceof Error ? e.message : 'Không thể xử lý. Hãy thử lại.'
type Section = 'architecture' | 'context' | 'tokenization'
const researchSections = [
  {id:'architecture' as Section, title:'Kiến trúc', sub:'CNN · LSTM · Transformer'},
  {id:'context' as Section, title:'Độ dài ngữ cảnh', sub:'32 · 64 · 128 token'},
  {id:'tokenization' as Section, title:'Tokenization', sub:'Word-level · BPE'},
]

function Note({children}: {children: ReactNode}) { return <div className="note"><CircleHelp size={16}/><span>{children}</span></div> }
function Loading({children}: {children: ReactNode}) { return <div className="loading" role="status"><LoaderCircle className="spin" size={18}/>{children}</div> }
function ErrorBox({text, retry}: {text: string; retry?: () => void}) { return <div className="error" role="alert">{text}{retry && <button onClick={retry}><RefreshCw size={14}/>Thử lại</button>}</div> }

export default function App() {
  const [page,setPage] = useState<'compare'|'predict'>('compare')
  const [section,setSection] = useState<Section>('architecture')
  const [health,setHealth] = useState<Health|null>(null)
  const [offline,setOffline] = useState(false)
  const [report,setReport] = useState<Report|null>(null)
  const [reportError,setReportError] = useState('')
  const [fullscreen,setFullscreen] = useState(false)
  const [screenError,setScreenError] = useState('')
  const [retry,setRetry] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    let active = true
    const poll = () => api<Health>('/health',undefined,controller.signal).then(h => { if(active) {setHealth(h);setOffline(false)} }).catch(() => {if(active)setOffline(true)})
    void poll(); const timer=setInterval(poll,2500)
    return () => {active=false;controller.abort();clearInterval(timer)}
  },[])
  useEffect(() => {
    const c = new AbortController(); setReportError('')
    api<Report>('/report',undefined,c.signal).then(setReport).catch(e => {if(!c.signal.aborted)setReportError(message(e))})
    return () => c.abort()
  },[retry])
  useEffect(() => {
    const change=()=>setFullscreen(Boolean(document.fullscreenElement))
    document.addEventListener('fullscreenchange',change)
    return ()=>document.removeEventListener('fullscreenchange',change)
  },[])
  async function expand() {
    try {if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
    catch {setScreenError('Trình duyệt chưa cho phép toàn màn hình. Bạn có thể dùng F11.')}
  }
  return <div className="shell">
    <a className="skip" href="#main">Đến nội dung chính</a>
    <header className="header">
      <button className="brand" onClick={()=>setPage('compare')} aria-label="Trang chủ Language Lab"><Atom size={28}/><span>Language Lab<small>NEURAL LANGUAGE MODELING</small></span></button>
      <span className="header-caption">Không gian thực nghiệm</span>
      <div className="header-right"><span className={`connection ${offline?'offline':''}`} title={health?.device_name}><i/>{offline?'Mất kết nối':health?`${health.device.startsWith('cuda')?'GPU':'CPU'} · Local`:'Đang kết nối'}</span><button className="icon-button" onClick={()=>void expand()} aria-label="Toàn màn hình" title="Trình chiếu toàn màn hình">{fullscreen?<Minimize size={18}/>:<Expand size={18}/>}</button></div>
    </header>
    <aside className="sidebar">
      <nav aria-label="Điều hướng chính" className="primary-nav">
        <span className="sidebar-label">KHÔNG GIAN LÀM VIỆC</span>
        <button className={page==='compare'?'active':''} aria-current={page==='compare'?'page':undefined} onClick={()=>setPage('compare')}><BarChart3 size={19}/>So sánh</button>
        <div className="research-tabs" role="tablist" aria-label="Câu hỏi nghiên cứu" aria-orientation="vertical" hidden={page!=='compare'}>
          {researchSections.map((item,i)=><button key={item.id} id={`research-tab-${item.id}`} role="tab" aria-selected={section===item.id} aria-controls={`research-panel-${item.id}`} tabIndex={section===item.id?0:-1} className={section===item.id?'selected':''} onClick={()=>setSection(item.id)} onKeyDown={event=>{
            const direction=event.key==='ArrowDown'||event.key==='ArrowRight'?1:event.key==='ArrowUp'||event.key==='ArrowLeft'?-1:0
            if(!direction&&event.key!=='Home'&&event.key!=='End')return
            event.preventDefault()
            const next=event.key==='Home'?0:event.key==='End'?researchSections.length-1:(i+direction+researchSections.length)%researchSections.length
            setSection(researchSections[next].id)
            document.getElementById(`research-tab-${researchSections[next].id}`)?.focus()
          }}><span className="question-number">Q{i+1}</span><span>{item.title}</span></button>)}
        </div>
        <button className={page==='predict'?'active':''} aria-current={page==='predict'?'page':undefined} onClick={()=>setPage('predict')}><ScanText size={19}/>Dự đoán</button>
      </nav>
      <div className="sidebar-footer"><span>WikiText-103</span><p>CNN · LSTM · Transformer</p><small>6 checkpoint · Huấn luyện từ đầu</small></div>
    </aside>
    <main id="main" tabIndex={-1}>
      {screenError && <ErrorBox text={screenError}/>}
      <section hidden={page!=='compare'}>
        <div className="page-heading"><div><span className="eyebrow">KẾT QUẢ THỰC NGHIỆM</span><h1>So sánh mô hình ngôn ngữ</h1><p>Đọc kết quả đánh giá, rồi kiểm chứng bằng ví dụ trực tiếp.</p></div><button className="button secondary" onClick={()=>setPage('predict')}>Nhập câu để dự đoán</button></div>
        {reportError?<ErrorBox text={reportError} retry={()=>setRetry(n=>n+1)}/>:report?<Comparison report={report} section={section}/>:<div className="panel"><Loading>Đang đọc các bảng đánh giá đã lưu…</Loading></div>}
      </section>
      <section hidden={page!=='predict'}>
        <div className="page-heading"><div><span className="eyebrow">SUY LUẬN TRỰC TIẾP</span><h1>Thử một câu mở đầu</h1><p>Đặt các mô hình cạnh nhau để quan sát cách chúng viết tiếp.</p></div></div>
        <Predictor health={health} visible={page==='predict'}/>
      </section>
    </main>
    <footer><span><Atom size={14}/>Language Lab · Huấn luyện từ đầu trên WikiText-103</span><span>6 checkpoint · CNN / LSTM / Transformer</span></footer>
  </div>
}

type Column = {key: string; label: string; digits?: number; help?: string}
const quality: Column[] = [{key:'nll',label:'NLL ↓',digits:3,help:'Cross-entropy trung bình; thấp hơn tốt hơn.'},{key:'ppl',label:'PPL ↓',help:'Perplexity; chỉ so sánh khi dùng cùng tokenizer và giao thức đánh giá.'},{key:'top1',label:'Top-1 ↑',help:'Phần trăm dự đoán đứng đầu khớp token gốc.'},{key:'top5',label:'Top-5 ↑',help:'Phần trăm token gốc nằm trong năm dự đoán cao nhất.'}]
function ResultsTable({rows,columns}: {rows: Row[]; columns: Column[]}) {
  return <div className="table-wrap"><table><thead><tr>{columns.map(c=><th key={c.key} title={c.help}>{c.label}</th>)}</tr></thead><tbody>{rows.map((r,i)=><tr key={i}>{columns.map((c,j)=><td key={c.key} className={j===0?'row-label':''}>{j===0&&c.key!=='context'&&<i className="model-dot" style={{background:rowColor(r)}}/>}{number(r[c.key],c.digits??2)}{['top1','top5','unk'].includes(c.key)?'%':''}</td>)}</tr>)}</tbody></table></div>
}
function PplBars({rows}: {rows: Row[]}) {
  const max=Math.max(...rows.map(r=>Number(r.ppl)))
  return <div className="ppl-bars" aria-label="So sánh perplexity; thấp hơn tốt hơn">{rows.map((r,i)=><div key={i} style={accent(rowColor(r))}><div><span>{String(r.model).replace(' word',' · word')}</span><strong>{number(r.ppl)}</strong></div><div className="bar-track"><i style={{width:`${100*Number(r.ppl)/max}%`}}/></div></div>)}</div>
}

function Comparison({report,section}: {report: Report;section:Section}) {
  const arch=section==='architecture'
  const rows=arch?report.architecture:report.context
  const current=researchSections.find(item=>item.id===section)!
  return <section role="tabpanel" id={`research-panel-${section}`} aria-labelledby={`research-tab-${section}`} tabIndex={0}>
    <div className="research-heading"><h2>{current.title}</h2><span>{current.sub}</span></div>
    {section==='tokenization'?<>
      <div className="panel report-panel"><div className="panel-heading"><div><span className="eyebrow muted">Q3 / CÙNG VĂN BẢN KIỂM THỬ</span><h2>Word và BPE biểu diễn dữ liệu thế nào?</h2></div><span className="badge">2.891 dòng · Không tính EOS</span></div><ResultsTable rows={report.tokenization} columns={[{key:'tokenizer',label:'Tokenizer'},{key:'tokens',label:'Số token',digits:0},{key:'unk',label:'UNK ↓'},{key:'tokens_per_word',label:'Token / từ',digits:3},{key:'coverage',label:'Từ / 128 token'}]}/><Note>BPE không có UNK trên tập này nhưng cần nhiều token hơn. Đây là so sánh biểu diễn dữ liệu; không dùng PPL giữa hai tokenizer để xếp hạng mô hình.</Note></div>
      <TokenComparison/>
    </>:<>
      <div className="results-grid"><section className="panel report-panel"><div className="panel-heading"><div><span className="eyebrow muted">{arch?'Q1 / CÙNG WORD-LEVEL VÀ CONTEXT 64':'Q2 / BA CHECKPOINT ĐÃ HUẤN LUYỆN'}</span><h2>{arch?'Chất lượng dự đoán trên tập test':'Ảnh hưởng của context khi huấn luyện'}</h2></div><span className="badge">{number(report.targets,0)} target</span></div><ResultsTable rows={rows} columns={[{key:'model',label:'Mô hình'},...quality]}/><p className="table-note">↓ thấp hơn tốt hơn · ↑ cao hơn tốt hơn · Cùng vị trí token đích và cách chấm.</p></section>
      <section className="panel chart-panel"><span className="eyebrow muted">PERPLEXITY ↓</span><h2>{arch?'Một góc nhìn về chất lượng':'Thêm ngữ cảnh, PPL thay đổi'}</h2><PplBars rows={rows}/><p>{arch?'Transformer word64 có PPL thấp nhất; LSTM nhỉnh hơn về Top-1 trong thí nghiệm này.':'Các checkpoint 32, 64 và 128 được huấn luyện riêng. Kết quả cũng chịu ảnh hưởng của điều kiện huấn luyện.'}</p></section></div>
      {arch?<details className="panel extra-results"><summary>Hiệu năng và số tham số <span>Kết quả benchmark đã lưu</span></summary><ResultsTable rows={report.architecture} columns={[{key:'model',label:'Mô hình'},{key:'parameters',label:'Tham số (triệu)'},{key:'forward_tps',label:'Forward (token/s) ↑',digits:0},{key:'generation_ms',label:'Sinh (ms/token) ↓'}]}/><p className="table-note">RTX 3050 Laptop · FP32 · Không dùng cache · Thời gian benchmark khác với thời gian chờ trên app.</p></details>:<section className="panel ablation-panel"><div className="panel-heading"><div><span className="eyebrow muted">THAY ĐỔI CỬA SỔ SUY LUẬN</span><h2>Giữ nguyên Transformer word128</h2></div><span className="badge">Một checkpoint · 5 mức ngữ cảnh</span></div><ResultsTable rows={report.ablation} columns={[{key:'context',label:'Context (token)',digits:0},...quality.slice(0,3)]}/><Note>Đây là thí nghiệm giảm ngữ cảnh của cùng một mô hình. Vị trí được đặt lại từ 0 trong mỗi cửa sổ; không đồng nhất với huấn luyện lại năm mô hình.</Note></section>}
      <LiveComparison key={section} section={section} report={report}/>
    </>}
    <p className="source">Bảng số liệu: kết quả đánh giá đã lưu · {report.source} · Ví dụ riêng lẻ không thay thế kết quả toàn tập.</p>
  </section>
}

function PredictionCard({p,color}: {p: Prediction;color: string}) {
  return <article className="prediction-card" style={accent(color)}><div className="prediction-title"><span className="model-icon"><Cpu size={17}/></span><h3>{p.label}</h3>{p.correct!==undefined&&<span className={`match ${p.correct?'yes':''}`}>{p.correct?<><Check size={12}/>Khớp token gốc</>:'Khác token gốc'}</span>}</div><div className="winner"><small>TOKEN CÓ XÁC SUẤT CAO NHẤT</small><strong lang="en">{p.winner.token}</strong><span>{pct(p.winner.probability)}</span></div>
    <div className="probabilities">{p.top.map((t,i)=><div className="probability-row" key={t.id}><span className="rank">{i+1}</span><span lang="en" title={`Token ID: ${t.id}`}>{t.token}</span><b>{pct(t.probability)}</b><div className="probability-track"><i style={{width:`${t.probability*100}%`}}/></div></div>)}</div>
    {p.target_rank!==undefined&&<p className="reference">Token gốc: hạng <b>#{number(p.target_rank,0)}</b> · {pct(p.target_probability!)}</p>}
    <div className="input-meta"><span>{p.input_tokens}/{p.total_tokens} token đầu vào được dùng</span><span>Context tối đa {p.context_limit}</span>{p.unknown>0&&<span className="unk-label">{p.unknown} UNK trong ngữ cảnh</span>}</div>
    <details className="input-details"><summary>Xem token mô hình nhận</summary><div className="input-pieces">{p.input_pieces.map((t,i)=><span key={i} title={`ID ${p.input_ids[i]}`}>{t}</span>)}</div></details>
  </article>
}

function LiveComparison({section,report}: {section:'architecture'|'context';report:Report}) {
  const [index,setIndex]=useState(0)
  const [result,setResult]=useState<Example|null>(null)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [level,setLevel]=useState(4)
  const controller=useRef<AbortController|null>(null)
  useEffect(()=>()=>controller.current?.abort(),[])
  async function run() {
    controller.current?.abort();controller.current=new AbortController()
    setBusy(true);setError('');setResult(null)
    try {setResult(await api<Example>('/compare/example',{section,index},controller.current.signal))}
    catch(e){if(!controller.current.signal.aborted)setError(message(e))}
    finally{setBusy(false)}
  }
  const isContext=section==='context'
  return <section className="live-section"><div className="section-title"><div><span className="eyebrow">VÍ DỤ SUY LUẬN TRỰC TIẾP</span><h2>{isContext?'Cùng checkpoint, thay đổi phần quá khứ':'Đối chiếu trên cùng một ngữ cảnh'}</h2></div><span className="live-label"><i/>Checkpoint thật</span></div>
    <div className="panel example-panel"><div className="example-controls"><label>Chọn ví dụ<select value={index} disabled={busy} onChange={e=>{setIndex(Number(e.target.value));setResult(null)}}>{report.examples.map(e=><option value={e.id} key={e.id}>{e.label}</option>)}</select></label><span>{isContext?'Một Transformer word128 · 8 / 16 / 32 / 64 / 128 token':'CNN, LSTM, Transformer · Cùng 64 token'}</span><button className="button primary" disabled={busy} onClick={()=>void run()}>{busy?<LoaderCircle size={16} className="spin"/>:<Search size={16}/>}Chạy so sánh</button></div>
      {!result&&<p className="example-preview" lang="en">{report.examples[index].prefix}<span className="next-slot">?</span></p>}
      {busy&&<Loading>Đang nạp mô hình nếu cần và tính dự đoán…</Loading>}{error&&<ErrorBox text={error}/>}
      {result&&<><div className="example-result-heading"><span className="badge">Token thực tế: <b lang="en">{result.target}</b></span><small>{result.source}</small></div>{isContext&&<div className="context-controls" aria-label="Chọn độ dài ngữ cảnh">{levels.map((n,i)=><button key={n} className={level===i?'active':''} onClick={()=>setLevel(i)}>{n} token</button>)}</div>}
      <p className="example-preview" lang="en">{isContext?'… ':''}{isContext?result.prefix_tokens.slice(-levels[level]).join(' '):result.prefix}<span className="next-slot">{result.target}</span></p>
      <div className={isContext?'context-example-grid':'prediction-grid'}>{isContext?<><PredictionCard p={result.predictions[level]} color={modelColor(result.predictions[level].model)}/><div className="context-chart-panel"><h3>Xác suất của “{result.target}”</h3><ContextChart result={result}/><Note>Thêm ngữ cảnh có thể làm xác suất tăng hoặc giảm ở một ví dụ cụ thể.</Note></div></>:result.predictions.map((p,i)=><PredictionCard key={p.model} p={p} color={modelColor(p.model)}/>)}</div></>}
      <Note>{isContext?'Năm dự đoán được tính khi nhấn Chạy so sánh; chuyển mức chỉ đổi kết quả đang xem.':'Token thực tế chỉ dùng đối chiếu; không đưa vị trí token đích vào đầu vào mô hình. Các từ khác vẫn có thể hợp lý.'}</Note>
    </div></section>
}

function ContextChart({result}: {result:Example}) {
  const ps=result.predictions.map(p=>p.target_probability!)
  const top=Math.max(.01,...ps)*1.15
  const y=(p:number)=>150-p/top*115
  const xs=[45,135,225,315,405]
  return <><svg viewBox="0 0 455 190" className="context-chart" role="img" aria-label="Xác suất token thực tế qua năm độ dài ngữ cảnh">{[0,.5,1].map(t=><g key={t}><line x1="45" x2="420" y1={y(top*t)} y2={y(top*t)} stroke="var(--border)"/><text x="0" y={y(top*t)+4}>{(100*top*t).toFixed(1)}%</text></g>)}<path d={ps.map((p,i)=>`${i===0?'M':'L'}${xs[i]},${y(p)}`).join(' ')} stroke={modelColor('transformer_word_c128')} strokeWidth="2.5" fill="none"/>{ps.map((p,i)=><g key={i}><circle cx={xs[i]} cy={y(p)} r="4" fill={modelColor('transformer_word_c128')}/><text x={xs[i]} y="176" textAnchor="middle">{levels[i]}</text></g>)}</svg><div className="context-values">{result.predictions.map((p,i)=><div key={i}><span>{levels[i]} token</span><strong>{pct(p.target_probability!)}</strong><small>Hạng #{p.target_rank}</small></div>)}</div></>
}

const presets=[{label:'Khoa học',text:'The scientist wanted to understand how language'},{label:'Thành phố',text:'In the middle of the city there was a'},{label:'Tên riêng',text:'Robert Boulter and Ben Whishaw appeared in the television series'}]
function Predictor({health,visible}: {health:Health|null;visible:boolean}) {
  const [text,setText]=useState(presets[0].text)
  const [group,setGroup]=useState('architecture')
  const [single,setSingle]=useState('transformer_word_c64')
  const [result,setResult]=useState<Predicted|null>(null)
  const [pending,setPending]=useState(false)
  const [error,setError]=useState('')
  const [outputMode,setOutputMode]=useState('continuation')
  const [wordCount,setWordCount]=useState('20')
  const [generation,setGeneration]=useState<Generation|null>(null)
  const currentJob=useRef<string|null>(null)
  const mounted=useRef(true)
  const visibleRef=useRef(visible)
  visibleRef.current=visible
  const active=Boolean(generation&&['running','stopping'].includes(generation.status))
  const busy=pending||active
  const validWords=Number.isInteger(Number(wordCount))&&Number(wordCount)>=1&&Number(wordCount)<=100
  const names=group==='architecture'?architecture:group==='context'?contexts:group==='tokenization'?tokenModels:[single]
  const controller=useRef<AbortController|null>(null)
  useEffect(()=>{
    mounted.current=true
    return()=>{mounted.current=false;controller.current?.abort();if(currentJob.current)void api(`/generate/${currentJob.current}/cancel`,{}).catch(()=>{})}
  },[])
  useEffect(()=>{
    if(!visible&&currentJob.current&&active)void api<Generation>(`/generate/${currentJob.current}/cancel`,{}).then(setGeneration).catch(e=>setError(message(e)))
  },[visible,active])
  useEffect(()=>{
    if(!generation||!active)return
    let stopped=false
    let timer:ReturnType<typeof setTimeout>
    const abort=new AbortController()
    const poll=async()=>{
      try{
        const next=await api<Generation>(`/generate/${generation.id}`,undefined,abort.signal)
        if(stopped)return
        setGeneration(next);setError(next.error||'')
        if(['running','stopping'].includes(next.status))timer=setTimeout(poll,200)
      }catch(e){if(!stopped){setError(message(e));timer=setTimeout(poll,1200)}}
    }
    timer=setTimeout(poll,150)
    return()=>{stopped=true;clearTimeout(timer);abort.abort()}
  },[generation?.id,active])
  const dirty=result&&(result.text!==text.trim()||result.predictions.map(p=>p.model).join()!==names.join())
  const generationDirty=generation&&(generation.text!==text.trim()||generation.max_words!==Number(wordCount)||generation.outputs.map(p=>p.model).join()!==names.join())
  async function run() {
    if(busy||!text.trim()||(outputMode==='continuation'&&!validWords))return
    controller.current=new AbortController();setPending(true);setError('');setResult(null);setGeneration(null)
    try{
      if(outputMode==='continuation'){
        // Do not abort a start request before its job ID is received: it must be
        // possible to cancel the server job if the user has already left the tab.
        const next=await api<Generation>('/generate',{text,models:names,max_words:Number(wordCount)})
        currentJob.current=next.id
        if(!mounted.current||!visibleRef.current){
          const cancelled=await api<Generation>(`/generate/${next.id}/cancel`,{})
          if(mounted.current)setGeneration(cancelled)
        }else setGeneration(next)
      }else setResult(await api<Predicted>('/predict',{text,models:names},controller.current.signal))
    }catch(e){if(mounted.current&&!controller.current.signal.aborted)setError(message(e))}
    finally{if(mounted.current)setPending(false)}
  }
  async function stop(){if(generation)try{setGeneration(await api<Generation>(`/generate/${generation.id}/cancel`,{}))}catch(e){setError(message(e))}}
  return <><section className="panel predict-input"><div className="panel-heading"><label className="eyebrow muted" htmlFor="predict-text">CÂU HOẶC ĐOẠN MỞ ĐẦU BẰNG TIẾNG ANH</label><span className="badge">{outputMode==='continuation'?`Viết tiếp tối đa ${validWords?wordCount:'—'} từ`:'Dự đoán 1 token tiếp theo'}</span></div><div className="preset-row">{presets.map(p=><button key={p.label} className="preset" disabled={busy} onClick={()=>setText(p.text)}>{p.label}</button>)}</div><textarea id="predict-text" lang="en" value={text} maxLength={5000} rows={3} disabled={busy} onChange={e=>setText(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey)){e.preventDefault();void run()}}}/>
    <div className="output-settings"><label>Kiểu đầu ra<select aria-label="Kiểu đầu ra" value={outputMode} disabled={busy} onChange={e=>setOutputMode(e.target.value)}><option value="continuation">Viết tiếp theo số từ</option><option value="token">Top-5 token tiếp theo</option></select></label>{outputMode==='continuation'&&<div className="word-settings"><label htmlFor="max-words">Số từ viết tiếp (tối đa)<input id="max-words" type="number" min="1" max="100" step="1" value={wordCount} disabled={busy} onChange={e=>setWordCount(e.target.value)} aria-invalid={!validWords}/></label><div className="word-presets" aria-label="Chọn nhanh số từ">{[10,20,50].map(n=><button key={n} disabled={busy} className={Number(wordCount)===n?'chosen':''} onClick={()=>setWordCount(String(n))}>{n} từ</button>)}</div></div>}</div>
    {outputMode==='continuation'&&<p className={`word-help ${!validWords?'invalid':''}`}>{validWords?'Nhập 1–100 từ. Không tính câu mở đầu và dấu câu; mô hình có thể kết thúc sớm tại EOS.':'Hãy nhập một số nguyên từ 1 đến 100.'}</p>}
    <div className="predict-controls"><label>Nhóm mô hình<select aria-label="Nhóm mô hình" value={group} disabled={busy} onChange={e=>setGroup(e.target.value)}><option value="architecture">CNN / LSTM / Transformer · Word64</option><option value="context">Transformer · Context 32 / 64 / 128</option><option value="tokenization">Transformer · Word128 / BPE128</option><option value="single">Chọn một mô hình</option></select></label>{group==='single'&&<label>Mô hình<select aria-label="Mô hình cụ thể" value={single} disabled={busy} onChange={e=>setSingle(e.target.value)}>{allModels.map(id=><option value={id} key={id}>{health?.models.find(m=>m.id===id)?.label||id}</option>)}</select></label>}<span className="control-hint">Ctrl + Enter để chạy</span>{active?<button className="button secondary" disabled={generation?.status==='stopping'} onClick={()=>void stop()}><Square size={15}/>{generation?.status==='stopping'?'Đang dừng…':'Dừng viết tiếp'}</button>:<button className="button primary" disabled={busy||!text.trim()||(outputMode==='continuation'&&!validWords)} onClick={()=>void run()}>{pending?<LoaderCircle size={17} className="spin"/>:<ScanText size={17}/>} {outputMode==='continuation'?'Viết tiếp văn bản':'Dự đoán token tiếp theo'}</button>}</div>
    <p className="table-note">{group==='context'?'Đây là ba checkpoint được huấn luyện riêng. Nếu câu ngắn hơn 32 token, cả ba có thể nhận cùng số token.':group==='tokenization'?'Hai tokenizer chia câu khác nhau; xác suất của các đơn vị khác nhau không dùng để xếp hạng chất lượng.':'Mỗi mô hình dùng tối đa số token trong cửa sổ context; không thêm EOS vào câu bạn nhập.'}</p>
    </section>{error&&<ErrorBox text={error}/>} {pending&&<div className="busy-panel"><Loading>Đang chuẩn bị suy luận từ checkpoint thật…</Loading><p>Lần đầu cần nạp mô hình; các lần sau dùng lại trọng số trong bộ nhớ.</p></div>}
    {outputMode==='continuation'&&generation?<><div className="section-title"><div><span className="eyebrow">VĂN BẢN VIẾT TIẾP</span><h2>Tối đa {generation.max_words} từ cho mỗi mô hình.</h2></div>{active&&<Loading>{generation.status==='stopping'?'Đang dừng…':'Mô hình đang viết tiếp…'}</Loading>}</div>{generationDirty&&<Note>Thiết lập đã đổi. Nhấn viết tiếp để tạo kết quả mới.</Note>}<GenerationResults job={generation}/><Note>Chữ xám là câu mở đầu; chữ đậm là phần sinh thực tế. Các mô hình chạy lần lượt. Số từ được đếm trên phần viết tiếp, không tính dấu câu. BPE có thể cần nhiều token cho một từ. Cùng seed 42, temperature 0,8, top-k 20; chặn PAD và UNK khi sinh.</Note></>:outputMode==='token'&&result?<><div className="section-title"><div><span className="eyebrow">KẾT QUẢ SUY LUẬN</span><h2>Các khả năng tiếp theo của câu.</h2></div><span className="live-label"><i/>Checkpoint thật</span></div>{dirty&&<Note>Đầu vào hoặc nhóm mô hình đã đổi. Nhấn dự đoán để cập nhật kết quả.</Note>}<div className="submitted-text" lang="en"><span>Đã dự đoán từ:</span>{result.text}<span className="next-slot">?</span></div><div className={`prediction-grid ${result.predictions.length===1?'single':result.predictions.length===2?'two':''}`}>{result.predictions.map((p,i)=><PredictionCard key={p.model} p={p} color={modelColor(p.model)}/>)}</div></>:!pending&&<div className="empty-state"><span><ScanText size={30}/></span><h2>Một câu mở đầu là đủ.</h2><p>Chọn số từ để mô hình viết tiếp một đoạn văn,<br/>hoặc chọn Top-5 để xem dự đoán token kế tiếp.</p></div>}
    <Note>Xác suất lấy từ toàn bộ từ vựng, không chuẩn hóa lại top-5. EOS là kết thúc chuỗi; UNK là token ngoài từ vựng. Với BPE, Ġ thường biểu diễn khoảng trắng và một token có thể chỉ là một phần của từ. Chưa có token gốc cho câu tự nhập nên không tính độ chính xác.</Note>
  </>
}

function GenerationResults({job}:{job:Generation}) {
  const statuses:Record<string,string>={waiting:'Đang chờ',loading:'Đang nạp mô hình',running:'Đang viết tiếp',done:'Hoàn thành',cancelled:'Đã dừng',error:'Có lỗi'}
  const reasons:Record<string,string>={word_limit:'Đã đạt số từ đã chọn.',eos:'Mô hình kết thúc tại EOS.',token_limit:'Đã dừng ở giới hạn token.',timeout:'Đã dừng ở giới hạn thời gian.',cancelled:'Đã dừng theo yêu cầu.',error:'Không thể hoàn thành.'}
  return <div className={`generation-grid ${job.outputs.length===1?'single':job.outputs.length===2?'two':''}`}>{job.outputs.map((o,i)=><article className="generation-card" key={`${job.id}:${o.model}`} style={accent(modelColor(o.model))}><div className="prediction-title"><span className="model-icon"><Cpu size={17}/></span><h3>{o.label}</h3></div><div className="generation-progress" data-status={o.status}><span>{['running','loading'].includes(o.status)&&<LoaderCircle size={13} className="spin"/>}{statuses[o.status]||o.status}</span><strong>{o.words}/{job.max_words} từ</strong></div><div className="continuation" lang="en"><span className="original-prompt">{job.text}</span>{o.kind==='word'?' ':''}<span className="generated-text">{o.text}</span></div>{o.reason&&<p className="generation-reason">{o.reason==='eos'&&o.words<job.max_words?'Mô hình kết thúc sớm (EOS).':reasons[o.reason]||o.reason}</p>}<TranslationPanel jobId={job.id} model={o.model} enabled={Boolean(o.text.trim())&&['done','cancelled'].includes(o.status)}/>{o.prediction&&<details className="generation-top5"><summary>Xem top-5 token đầu tiên và ngữ cảnh</summary><PredictionCard p={o.prediction} color={modelColor(o.model)}/></details>}</article>)}</div>
}

function TranslationPanel({jobId,model,enabled}:{jobId:string;model:string;enabled:boolean}) {
  const [result,setResult]=useState<Translation|null>(null)
  const [shown,setShown]=useState(false)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const controller=useRef<AbortController|null>(null)
  useEffect(()=>()=>controller.current?.abort(),[])
  async function translate(){
    if(result){setShown(v=>!v);return}
    controller.current=new AbortController();setBusy(true);setError('')
    try{const r=await api<Translation>(`/generate/${jobId}/translate`,{model},controller.current.signal);setResult(r);setShown(true)}
    catch(e){if(!controller.current.signal.aborted)setError(message(e))}
    finally{if(!controller.current.signal.aborted)setBusy(false)}
  }
  return <div className="translation-section"><button className="translate-button" disabled={!enabled||busy} onClick={()=>void translate()} title="Dịch cả câu mở đầu và phần viết tiếp sang tiếng Việt" aria-expanded={shown}>{busy?<LoaderCircle size={15} className="spin"/>:<Languages size={16}/>} {busy?'Đang dịch trên máy…':result?(shown?'Ẩn bản dịch':'Hiện bản dịch tiếng Việt'):error?'Thử dịch lại':'Dịch sang tiếng Việt'}</button>{busy&&<p className="translation-help" role="status">Lần đầu cần nạp bộ dịch; bản tiếng Anh vẫn giữ nguyên.</p>}{error&&<p className="translation-error" role="alert">{error}</p>}{shown&&result&&<div className="translation-box" lang="vi"><span className="translation-label"><Languages size={13}/>TIẾNG VIỆT</span><p className="translated-text">{result.translation}</p><small>Bản dịch toàn đoạn · Bộ dịch riêng chạy trên máy · Chỉ hỗ trợ đọc hiểu.</small></div>}</div>
}

const tokenizerText='Robert Boulter and Ben Whishaw appeared in the television series The Bill.'
function TokenComparison() {
  const [text,setText]=useState(tokenizerText)
  const [result,setResult]=useState<Tokenized|null>(null)
  const [selected,setSelected]=useState<TokenItem|null>(null)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const controller=useRef<AbortController|null>(null)
  const sequence=useRef(0)
  async function run(value:string) {
    const seq=++sequence.current
    controller.current?.abort();controller.current=new AbortController()
    setBusy(true);setError('');setSelected(null);setResult(null)
    try{const r=await api<Tokenized>('/tokenize',{text:value},controller.current.signal);if(seq===sequence.current)setResult(r)}
    catch(e){if(seq===sequence.current&&!controller.current.signal.aborted)setError(message(e))}
    finally{if(seq===sequence.current)setBusy(false)}
  }
  useEffect(()=>{void run(tokenizerText);return()=>{sequence.current++;controller.current?.abort()}},[])
  return <section className="live-section"><div className="section-title"><div><span className="eyebrow">TRỰC QUAN HÓA TOKENIZER</span><h2>Cùng một câu, hai cách chia token.</h2></div></div><div className="panel"><label htmlFor="token-text" className="sr-only">Văn bản phân tích token</label><textarea id="token-text" lang="en" value={text} maxLength={5000} onChange={e=>setText(e.target.value)} rows={2}/><div className="token-actions"><span>Chọn một khối token để xem ID và đoạn văn bản gốc.</span><button className="button secondary" disabled={busy||!text.trim()} onClick={()=>void run(text)}><ScanText size={16}/>Phân tích token</button></div>{error&&<ErrorBox text={error}/>} {busy&&<Loading>Đang chạy hai tokenizer gốc…</Loading>}{result&&<>{text.trim()!==result.text&&<Note>Văn bản đã thay đổi; phân tích lại để cập nhật.</Note>}<div className="token-grid">{result.results.map((r,i)=><div className="token-column" key={r.kind} style={accent(tokenColors[i])}><div className="token-column-heading"><h3>{i?'Subword-level BPE':'Word-level'}</h3><span><b>{r.count}</b> token <em>·</em><b className={r.unknown?'unk-label':''}>{r.unknown}</b> UNK</span></div><div className="token-cloud" lang="en">{r.tokens.map((t,index)=><button key={index} className={`token-chip ${t.unknown?'unknown':''}`} aria-pressed={selected===t} title={`ID ${t.id} · ${JSON.stringify(t.original)}`} onClick={()=>setSelected(t)}>{t.token}</button>)}</div></div>)}</div><div className="token-inspector" aria-live="polite">{selected?<>Token <b>{selected.token}</b> · ID <b>{selected.id}</b> · Văn bản gốc <b>{JSON.stringify(selected.original)}</b> · Vị trí [{selected.start}, {selected.end})</>:<>Word dùng từ vựng cố định; BPE có thể tách tên hiếm thành nhiều phần.</>}</div></>}
    </div></section>
}
