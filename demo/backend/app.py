from contextlib import asynccontextmanager
import logging
import mimetypes
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .engine import LanguageLab, BusyError, ROOT
from .translation import TranslationUnavailable

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    app.state.lab = LanguageLab()
    yield
    with app.state.lab.jobs_lock:
        for job in app.state.lab.jobs.values():
            job['cancel'].set()


app = FastAPI(title='Language Lab · So sánh và dự đoán', lifespan=lifespan)


@app.exception_handler(BusyError)
async def busy(request, exc):
    return JSONResponse(status_code=409, content={'detail': str(exc)})


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse(status_code=400, content={'detail': str(exc)})


@app.exception_handler(TranslationUnavailable)
async def translation_unavailable(request, exc):
    log.warning('Local translator unavailable; run python -m demo.backend.prepare_translation', exc_info=exc)
    return JSONResponse(status_code=503, content={'detail': str(exc)})


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    return JSONResponse(status_code=422, content={'detail': 'Dữ liệu chưa hợp lệ. Kiểm tra nội dung, mô hình và giới hạn độ dài.'})


@app.exception_handler(Exception)
async def inference_error(request, exc):
    log.exception('Language Lab request failed', exc_info=exc)
    return JSONResponse(status_code=500, content={'detail': 'Không thể xử lý lúc này. Hãy thử lại hoặc kiểm tra cửa sổ chạy app.'})


class Text(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class Predict(Text):
    models: list[str] = Field(min_length=1, max_length=6)


class Generate(Predict):
    max_words: int = Field(default=20, ge=1, le=100, strict=True)


class Example(BaseModel):
    section: Literal['architecture', 'context']
    index: int = Field(default=0, ge=0, le=2)


class Translate(BaseModel):
    model: str = Field(min_length=1, max_length=80)


@app.get('/api/health')
def health(request: Request):
    return request.app.state.lab.health()


@app.get('/api/report')
def report(request: Request):
    return request.app.state.lab.report


@app.post('/api/predict')
def predict(body: Predict, request: Request):
    return request.app.state.lab.predict_text(body.text, body.models)


@app.post('/api/compare/example')
def example(body: Example, request: Request):
    return request.app.state.lab.compare_example(body.section, body.index)


@app.post('/api/tokenize')
def tokenize(body: Text, request: Request):
    return request.app.state.lab.tokenize(body.text)


@app.post('/api/generate')
def generate(body: Generate, request: Request):
    return request.app.state.lab.start_generation(body.text, body.models, body.max_words)


@app.get('/api/generate/{jid}')
def generation(jid: str, request: Request):
    return request.app.state.lab.generation(jid)


@app.post('/api/generate/{jid}/cancel')
def cancel_generation(jid: str, request: Request):
    return request.app.state.lab.cancel_generation(jid)


@app.post('/api/generate/{jid}/translate')
def translate_generation(jid: str, body: Translate, request: Request):
    return request.app.state.lab.translate_generation(jid, body.model)


dist = ROOT / 'demo/frontend/dist'
if dist.exists():
    # Override Windows registry associations which can label .js as text/plain.
    mimetypes.add_type('text/javascript', '.js')
    mimetypes.add_type('text/javascript', '.mjs')
    mimetypes.add_type('text/css', '.css')
    app.mount('/', StaticFiles(directory=str(dist), html=True), name='frontend')
