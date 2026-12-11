from fastapi import APIRouter
from ai.model_audit import review_models
from backtest.worker import run_cpu
from config.settings import settings

router = APIRouter(prefix='/ai/models', tags=['Model audit'])


@router.get('/audit')
async def model_audit():
    return await run_cpu(review_models, base_dir=settings.base_dir)
