from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ai.features import build_features
from config.settings import settings
from core.logger import get_logger

logger = get_logger(__name__)


class SpotAIPredictor:
    """محرك التنبؤ المجمّع (Ensemble AI) مع قراءة العتبة المثلى المحفوظة لكل فريم."""

    def __init__(self, timeframe: str) -> None:
        self.timeframe = timeframe
        self.model_path: Path = settings.base_dir / "models" / f"spot_lgbm_{timeframe}.joblib"
        self.ensemble_models: dict[str, tuple[float, Any]] = {}
        self.legacy_model: Any = None
        self.feature_columns: list[str] = []
        self.optimal_threshold_pct: float | None = None
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            logger.warning(
                "لا يوجد نموذج ذكاء اصطناعي مدرب لفريم %s في المسار: %s (سيتم الاكتفاء بالتحليل الفني).",
                self.timeframe,
                self.model_path,
            )
            return

        try:
            artifact: dict[str, Any] = joblib.load(self.model_path)
            self.feature_columns = list(artifact["feature_columns"])
            if "optimal_threshold_pct" in artifact and artifact["optimal_threshold_pct"] is not None:
                self.optimal_threshold_pct = float(artifact["optimal_threshold_pct"])

            if "ensemble_models" in artifact:
                self.ensemble_models = artifact["ensemble_models"]
            elif "model" in artifact:
                self.legacy_model = artifact["model"]

            logger.info(
                "تم تحميل نموذج AI لفريم %s بنجاح (العتبة المثلى: %s%%).",
                self.timeframe,
                self.optimal_threshold_pct if self.optimal_threshold_pct is not None else "غير محددة",
            )
        except Exception as exc:
            logger.error("فشل تحميل نموذج الذكاء الاصطناعي: %s", exc)

    @property
    def is_ready(self) -> bool:
        return bool(self.feature_columns) and (
            bool(self.ensemble_models) or self.legacy_model is not None
        )

    def predict_probability(
        self,
        df: pd.DataFrame,
        btc_df: pd.DataFrame | None = None,
    ) -> float | None:
        """حساب نسبة احتمالية نجاح الصفقة (0% إلى 100%) لآخر شمعة مغلقة."""
        if not self.is_ready:
            return None

        try:
            enriched = build_features(df, btc_df=btc_df)
            closed_row = enriched.iloc[[-2]][self.feature_columns]
            if closed_row.isna().any().any():
                return None

            if self.ensemble_models:
                weighted_prob = 0.0
                for weight, clf in self.ensemble_models.values():
                    weighted_prob += weight * float(clf.predict_proba(closed_row)[0, 1])
                prob_success = weighted_prob * 100.0
            else:
                prob_success = float(self.legacy_model.predict_proba(closed_row)[0, 1]) * 100.0

            return round(prob_success, 2)
        except Exception as exc:
            logger.warning("تعذر حساب توقع الذكاء الاصطناعي: %s", exc)
            return None