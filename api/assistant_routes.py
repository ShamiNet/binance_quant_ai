import asyncio
from pathlib import Path
import time
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ai.learning_assistant import AssistantError, GeminiSettings, answer, validate_settings

router = APIRouter(prefix='/assistant', tags=['Learning assistant'])
_settings = GeminiSettings(Path(__file__).resolve().parents[1] / 'state/gemini_secret.json')
_busy = asyncio.Lock()
_last_request = 0.


class HistoryItem(BaseModel):
    role: Literal['user', 'model']
    text: str = Field(min_length=1, max_length=4096)


class InterfaceContext(BaseModel):
    model_config = ConfigDict(extra='ignore')
    screen: str = Field(default='', max_length=80)
    symbol: str = Field(default='', max_length=25)
    timeframe: str = Field(default='', max_length=8)
    element: str = Field(default='', max_length=180)
    element_help: str = Field(default='', max_length=1536)
    captured_at: str = Field(default='', max_length=45)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4096)
    history: list[HistoryItem] = Field(default_factory=list, max_length=12)
    context: InterfaceContext = Field(default_factory=InterfaceContext)
    use_search: bool = True


@router.get('/status')
async def status():
    return _settings.public()


@router.post('/settings')
async def configure(request: Request):
    # Manual validation prevents framework validation responses echoing a key.
    if int(request.headers.get('content-length', '0')) > 4096:
        raise HTTPException(status_code=413, detail='حجم الإعدادات غير صالح.')
    try:
        data = await request.json()
        if not isinstance(data, dict) or set(data) - {'api_key', 'model', 'name', 'profile_id'}:
            raise ValueError()
        key, model = data.get('api_key'), data.get('model')
        if key is not None and not isinstance(key, str) or not isinstance(model, str):
            raise ValueError()
        if any(data.get(field) is not None and not isinstance(data[field], str) for field in ('name', 'profile_id')):
            raise ValueError()
    except (ValueError, TypeError):
        raise HTTPException(status_code=422, detail='صيغة إعدادات المساعد غير صالحة.') from None
    if _busy.locked():
        raise HTTPException(status_code=429, detail='المساعد مشغول بطلب؛ انتظر اكتماله.')
    async with _busy:
        try:
            return await validate_settings(_settings, key, model, data.get('name'), data.get('profile_id'))
        except AssistantError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from None


class ProfileRequest(BaseModel):
    profile_id: str = Field(min_length=1, max_length=80)


@router.post('/active')
async def activate(req: ProfileRequest):
    if _busy.locked():
        raise HTTPException(status_code=429, detail='انتظر انتهاء السؤال قبل تبديل المفتاح.')
    async with _busy:
        try:
            return _settings.activate(req.profile_id)
        except AssistantError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from None


@router.post('/profiles/remove')
async def remove(req: ProfileRequest):
    if _busy.locked():
        raise HTTPException(status_code=429, detail='انتظر انتهاء السؤال قبل حذف المفتاح.')
    async with _busy:
        return _settings.remove(req.profile_id)


@router.post('/chat')
async def chat(req: ChatRequest):
    global _last_request
    if not req.message.strip():
        raise HTTPException(status_code=422, detail='اكتب سؤالًا أولًا.')
    if sum(len(item.text) for item in req.history) > 24 * 1024:
        raise HTTPException(status_code=422, detail='المحادثة طويلة؛ ابدأ محادثة جديدة.')
    if _busy.locked() or time.monotonic() - _last_request < 2:
        raise HTTPException(status_code=429, detail='انتظر قليلًا قبل إرسال سؤال آخر.')
    async with _busy:
        _last_request = time.monotonic()
        try:
            return await answer(_settings, req.message.strip(),
                [item.model_dump() for item in req.history], req.context.model_dump(), req.use_search)
        except AssistantError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from None
