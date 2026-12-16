import asyncio
from pathlib import Path
import time
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ai.learning_assistant import AssistantError, GeminiSettings, answer, validate_settings, prepare_interface_context
from storage.assistant_conversations import ConversationStore

router = APIRouter(prefix='/assistant', tags=['Learning assistant'])
_settings = GeminiSettings(Path(__file__).resolve().parents[1] / 'state/gemini_secret.json')
_busy = asyncio.Lock()
_last_request = 0.
_conversations = ConversationStore(Path(__file__).resolve().parents[1] / 'state/assistant_chats.sqlite3')


class HistoryItem(BaseModel):
    role: Literal['user', 'model']
    text: str = Field(min_length=1, max_length=4096)


class SnapshotModel(BaseModel):
    model_config = ConfigDict(extra='ignore', allow_inf_nan=False)


class AdvisorySnapshot(SnapshotModel):
    action: str | None = Field(default=None, max_length=40)
    headline: str | None = Field(default=None, max_length=512)
    rationale: str | None = Field(default=None, max_length=1024)
    target_price: float | None = Field(default=None, gt=0)
    invalidation_price: float | None = Field(default=None, gt=0)
    confidence_pct: float | None = Field(default=None, ge=0, le=1e2)


class FrameSnapshot(SnapshotModel):
    bias: str | None = Field(default=None, max_length=40)
    score: float | None = None
    rsi: float | None = Field(default=None, ge=0, le=1e2)


class MtfSnapshot(SnapshotModel):
    consensus_pct: float | None = Field(default=None, ge=0, le=1e2)
    overall_bias: str | None = Field(default=None, max_length=40)
    summary: str | None = Field(default=None, max_length=512)
    frames: dict[Annotated[str, Field(max_length=8)], FrameSnapshot] = Field(default_factory=dict, max_length=8)


PriceKey = Literal['price', 'entry_price', 'stop_loss', 'take_profit_1', 'take_profit_2']
DisplayPrice = Annotated[str, Field(max_length=32, pattern=r'^-?\d+(?:\.\d+)?$')]


class MarketSnapshot(SnapshotModel):
    schema_version: Literal[1] = 1
    source: Literal['client_display'] = 'client_display'
    symbol: str = Field(max_length=25)
    timeframe: str = Field(max_length=8)
    quote_asset: Literal['USDT'] = 'USDT'
    updated_at: str | None = Field(default=None, max_length=45)
    report_response_at: str | None = Field(default=None, max_length=45)
    age_seconds: float | None = Field(default=None, ge=0)
    stale: bool = True
    server_online: bool = False
    refreshing: bool = False
    auto_refresh: bool = False
    selection_matches_report: bool = True
    requested_symbol: str = Field(default='', max_length=25)
    requested_timeframe: str = Field(default='', max_length=8)
    price: float | None = Field(default=None, gt=0)
    entry_price: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    take_profit_1: float | None = Field(default=None, gt=0)
    take_profit_2: float | None = Field(default=None, gt=0)
    displayed_prices: dict[PriceKey, DisplayPrice | None] = Field(default_factory=dict)
    signal: str | None = Field(default=None, max_length=40)
    model_loaded: bool = False
    ai_confidence_pct: float | None = Field(default=None, ge=0, le=1e2)
    ai_threshold_pct: float | None = Field(default=None, ge=0, le=1e2)
    indicators: dict[Literal['rsi', 'ema20', 'ema50', 'macd', 'macd_signal', 'macd_hist', 'atr', 'vol_ratio'], float | None] = Field(default_factory=dict)
    advisory: AdvisorySnapshot | None = None
    mtf: MtfSnapshot | None = None
    order_flow: dict[Literal['bid_ask_ratio', 'imbalance_pct', 'spread_pct', 'net_delta_usdt', 'volume_delta_pct'], float | None] = Field(default_factory=dict)


class InterfaceContext(BaseModel):
    model_config = ConfigDict(extra='ignore')
    screen: str = Field(default='', max_length=80)
    symbol: str = Field(default='', max_length=25)
    timeframe: str = Field(default='', max_length=8)
    element: str = Field(default='', max_length=180)
    element_help: str = Field(default='', max_length=1536)
    captured_at: str = Field(default='', max_length=45)
    market: MarketSnapshot | None = None


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4096)
    history: list[HistoryItem] = Field(default_factory=list, max_length=12)
    context: InterfaceContext = Field(default_factory=InterfaceContext)
    use_search: bool = True
    conversation_id: str | None = Field(default=None, min_length=32, max_length=36)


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
        if req.conversation_id:
            try:
                _conversations.get(req.conversation_id)
            except KeyError:
                raise HTTPException(status_code=404, detail='المحادثة غير موجودة؛ ابدأ محادثة جديدة.') from None
        try:
            interface = prepare_interface_context(req.context.model_dump())
            result = await answer(_settings, req.message.strip(),
                [item.model_dump() for item in req.history], interface, req.use_search)
        except AssistantError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from None
        if interface.get('market') is not None:
            result['interface_snapshot'] = interface
        try:
            result['conversation_id'] = _conversations.append(req.conversation_id, req.message.strip(), result)
        except Exception:
            result['conversation_id'] = req.conversation_id
            result['storage_warning'] = 'وصل الرد، لكن تعذر حفظه في السجل. صدّره قبل إغلاق المحادثة.'
        return result


@router.get('/conversations')
async def conversations():
    return {'conversations': _conversations.list()}


@router.get('/conversations/{identity}')
async def conversation(identity: str):
    try:
        return _conversations.get(identity)
    except KeyError:
        raise HTTPException(status_code=404, detail='المحادثة غير موجودة.') from None


@router.get('/conversations/{identity}/export')
async def export_conversation(identity: str, format: Literal['markdown', 'json'] = 'markdown'):
    try:
        return _conversations.export(identity, format)
    except KeyError:
        raise HTTPException(status_code=404, detail='المحادثة غير موجودة.') from None


@router.post('/conversations/{identity}/remove')
async def remove_conversation(identity: str):
    if _busy.locked():
        raise HTTPException(status_code=429, detail='انتظر انتهاء السؤال قبل حذف محادثة.')
    async with _busy:
        _conversations.remove(identity)
    return {'removed': True}
