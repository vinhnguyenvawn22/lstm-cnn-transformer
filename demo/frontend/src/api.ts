export async function api<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, {
      method: body === undefined ? 'GET' : 'POST',
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body), signal,
    })
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new Error('Chưa kết nối được máy suy luận. Hãy kiểm tra app đã được khởi động.')
  }
  const data = await response.json().catch(() => ({}))
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Không thể xử lý yêu cầu. Hãy thử lại.')
  return data as T
}

export type Model = {id: string; label: string; kind: string; context: number}
export type Health = {device: string; device_name: string; activity: string; loaded: string[]; models: Model[]}
export type Piece = {id: number; token: string; probability: number}
export type Prediction = {model: string; label: string; kind: string; context_limit: number;
  input_tokens: number; total_tokens: number; input_pieces: string[]; input_ids: number[]; unknown: number;
  top: Piece[]; winner: Piece; target_probability?: number; target_rank?: number; correct?: boolean}
export type Predicted = {text: string; predictions: Prediction[]}
export type Translation = {source_text: string; translation: string; model: string; direction: string; chunks: number; cached: boolean}
export type Generation = {id: string; text: string; max_words: number; status: string; error: string|null;
  seed: number; temperature: number; top_k: number;
  outputs: {model: string; label: string; kind: string; text: string; words: number; tokens: number;
    status: string; reason: string|null; prediction: Prediction|null}[]}
export type Example = {section: string; example: number; prefix: string; prefix_tokens: string[];
  target: string; predictions: Prediction[]; source: string}
export type Row = Record<string, number | string>
export type Report = {source: string; targets: number; architecture: Row[]; context: Row[];
  ablation: Row[]; tokenization: Row[]; examples: {id: number; label: string; prefix: string}[]}
export type TokenItem = {id: number; token: string; original: string; start: number; end: number; unknown: boolean}
export type Tokenized = {text: string; results: {kind: string; count: number; unknown: number;
  coverage_end: number; coverage_words: number; budget_full: boolean; tokens: TokenItem[]}[]}
