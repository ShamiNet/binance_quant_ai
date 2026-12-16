from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, roc_auc_score
from ai.model_quality import training_windows, checked_folds, holdout_quality, probabilities
from xgboost import XGBClassifier

from ai.features import FEATURE_COLUMNS, build_features, create_triple_barrier_labels
from config.settings import settings
from core.logger import get_logger
from ai.temporal_validation import PurgedTimestampSplit, validate_training_history
from backtest.history import closed_history
from ai.provenance import training_provenance
from ai.portable_xgb import make_ensemble_portable
from ai.auto_store import dump_artifact
from ai.training_guard import serialized_training

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = get_logger(__name__)


@dataclass(frozen=True)
class TrainingMetrics:
    timeframe: str
    total_samples: int
    train_samples: int
    test_samples: int
    positive_rate_pct: float
    test_accuracy_pct: float
    test_precision_pct: float
    test_roc_auc: float
    best_params: dict[str, Any]
    top_features: list[str]
    model_path: Path
    optimal_threshold_pct: float = 42.0


class SpotAIModelTrainer:
    """مدرب احترافي يجمع Optuna و Purged Walk-Forward و Ensemble المعاير زمنياً مع SHAP."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir if models_dir is not None else settings.base_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def get_model_path(self, timeframe: str) -> Path:
        return self.models_dir / f"spot_lgbm_{timeframe}.joblib"

    def _extract_top_features_shap(
        self,
        model: lgb.LGBMClassifier,
        X_sample: pd.DataFrame,
        top_k: int = 5,
    ) -> list[str]:
        """استخراج أقوى المؤشرات تأثيراً باستخدام قيم SHAP مع بديل آمن."""
        try:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_sample)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            mean_abs = np.abs(shap_vals).mean(axis=0)
            ranked = pd.Series(mean_abs, index=FEATURE_COLUMNS).sort_values(ascending=False)
            return list(ranked.head(top_k).index)
        except Exception as exc:
            logger.warning("تعذر حساب SHAP، سيتم استخدام أهمية الميزات القياسية: %s", exc)
            importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
            return list(importances.head(top_k).index)

    @serialized_training
    def train_from_datasets(
        self,
        symbol_dfs: dict[str, pd.DataFrame],
        timeframe: str,
        horizon: int = 24,
        n_trials: int = 35,
    ) -> TrainingMetrics:
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Label horizon must be a positive integer.")
        btc_df = symbol_dfs.get("BTC/USDT")
        prepared_frames: list[pd.DataFrame] = []

        for symbol, df in symbol_dfs.items():
            try:
                df = closed_history(df, timeframe)
                validate_training_history(df, timeframe)
                context = closed_history(btc_df, timeframe) if btc_df is not None else None
                if context is not None:
                    validate_training_history(context, timeframe)
                feat_df = build_features(df, btc_df=context)
                labeled_df = create_triple_barrier_labels(feat_df, horizon=horizon)

                # تصفية Meta-Labeling: التركيز على الإشارات الصاعدة الأولية
                candidate_mask = (
                    (labeled_df["close"] > labeled_df["ema_50"])
                    & (labeled_df["ema_20"] > labeled_df["ema_50"])
                    & (labeled_df["macd_hist"] > 0)
                )
                candidates = labeled_df.loc[candidate_mask].copy()
                candidates["symbol"] = symbol
                prepared_frames.append(candidates)
            except Exception as exc:
                logger.warning("تم تخطي %s أثناء تجهيز بيانات التدريب: %s", symbol, exc)

        if not prepared_frames:
            raise RuntimeError("لا توجد بيانات صالحة لتدريب النموذج.")

        full_df = pd.concat(prepared_frames, axis=0).sort_index()
        total_samples = len(full_df)
        if total_samples < 400:
            raise ValueError(f"عدد العينات المرشحة قليل جداً للتدريب ({total_samples} عينة).")

        # تقسيم زمني صارم مع فجوة عزل (Embargo) لمنع تداخل صفقات الحواجز الثلاثة
        embargo = max(horizon * 2, 24)
        duration = pd.Timedelta(timeframe.replace('m', 'min'))
        train_df, threshold_df, test_df = training_windows(full_df, duration * embargo)
        if not np.isfinite(full_df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
            raise ValueError("Non-finite training features.")

        X_train = train_df[FEATURE_COLUMNS]
        y_train = train_df["target"].astype(int)
        X_test = test_df[FEATURE_COLUMNS]
        y_test = test_df["target"].astype(int)

        logger.info(
            "بدء تحسين المعاملات عبر Optuna (%d تجربة) مع Purged Walk-Forward...",
            n_trials,
        )

        tscv = PurgedTimestampSplit(n_splits=4, embargo=duration * embargo)

        tuning_folds = checked_folds(tscv, X_train, y_train)

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 120, 420),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 8, 31),
                "max_depth": trial.suggest_int("max_depth", 3, 6),
                "min_child_samples": trial.suggest_int("min_child_samples", 25, 90),
                "subsample": trial.suggest_float("subsample", 0.65, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 0.95),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
                "random_state": 42,
                "verbose": -1,
                "n_jobs": 1,
            }

            fold_scores: list[float] = []
            for tr_idx, val_idx in tuning_folds:
                X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
                X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]
                clf = lgb.LGBMClassifier(**params)
                clf.fit(X_tr, y_tr)
                preds = clf.predict_proba(X_va)[:, 1]
                auc_val = float(roc_auc_score(y_va, preds))
                ap_val = float(average_precision_score(y_va, preds))
                fold_scores.append(0.60 * auc_val + 0.40 * ap_val)

            return float(np.mean(fold_scores))

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best_lgb_params = {**study.best_params, "random_state": 42, "verbose": -1, "n_jobs": 1}

        logger.info(
            "اكتمل Optuna (أفضل معيار مركب: %.4f). جاري تدريب النماذج الثلاثة المعايرة زمنياً...",
            study.best_value,
        )

        # تقسيم زمني للمعايرة (TimeSeriesSplit) لمنع أي تسرب مستقبلي
        cal_cv = PurgedTimestampSplit(n_splits=3, embargo=duration * embargo)

        checked_folds(cal_cv, X_train, y_train)

        # 1. LightGBM معاير زمنياً
        base_lgb = lgb.LGBMClassifier(**best_lgb_params)
        cal_lgb = CalibratedClassifierCV(base_lgb, method="sigmoid", cv=cal_cv)
        cal_lgb.fit(X_train, y_train)

        # 2. CatBoost معاير زمنياً
        base_cat = CatBoostClassifier(
            iterations=320,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=5.0,
            random_seed=42,
            verbose=0,
            thread_count=1,
            allow_writing_files=False,
        )
        cal_cat = CalibratedClassifierCV(base_cat, method="sigmoid", cv=cal_cv)
        cal_cat.fit(X_train, y_train)

        # 3. XGBoost معاير زمنياً
        base_xgb = XGBClassifier(
            n_estimators=260,
            learning_rate=0.025,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )
        cal_xgb = CalibratedClassifierCV(base_xgb, method="sigmoid", cv=cal_cv)
        cal_xgb.fit(X_train, y_train)

        # استخراج أهم 5 ميزات عبر SHAP على عينة حديثة من التدريب
        base_lgb.fit(X_train, y_train)
        shap_sample = X_train.iloc[-min(1500, len(X_train)) :]
        top_features = self._extract_top_features_shap(base_lgb, shap_sample, top_k=5)

        # فترة مستقلة عن ضبط المعاملات والمعايرة والاختبار النهائي
        val_slice = threshold_df[FEATURE_COLUMNS]
        val_prob = (
            0.40 * cal_lgb.predict_proba(val_slice)[:, 1]
            + 0.35 * cal_cat.predict_proba(val_slice)[:, 1]
            + 0.25 * cal_xgb.predict_proba(val_slice)[:, 1]
        )
        optimal_threshold = float(np.clip(np.quantile(probabilities(val_prob), 0.70), 0.35, 0.65))

        # التنبؤ المجمّع (Soft Voting Ensemble) على بيانات الاختبار المعزولة تماماً
        prob_lgb = cal_lgb.predict_proba(X_test)[:, 1]
        prob_cat = cal_cat.predict_proba(X_test)[:, 1]
        prob_xgb = cal_xgb.predict_proba(X_test)[:, 1]
        y_prob = (0.40 * prob_lgb) + (0.35 * prob_cat) + (0.25 * prob_xgb)
        quality = holdout_quality(y_test, y_prob, optimal_threshold)
        y_pred = (y_prob >= optimal_threshold).astype(int)

        acc = float(accuracy_score(y_test, y_pred)) * 100.0
        prec = float(precision_score(y_test, y_pred, zero_division=0)) * 100.0
        auc = quality["roc_auc"]

        pos_rate = float(full_df["target"].mean()) * 100.0
        opt_thresh_pct = round(optimal_threshold * 100.0, 2)

        # Include the threshold window in the model's information cutoff.
        provenance = training_provenance(pd.concat([train_df, threshold_df]), test_df, FEATURE_COLUMNS, horizon)
        provenance.update(fit_end=train_df.index.max().isoformat(), fit_rows=len(train_df),
                          threshold_selection="purged_validation_probability_quantile",
                          threshold_start=threshold_df.index.min().isoformat(),
                          threshold_end=threshold_df.index.max().isoformat(),
                          threshold_rows=len(threshold_df), embargo_bars=embargo)

        artifact: dict[str, Any] = {
            "ensemble_models": {
                "lgb": (0.40, cal_lgb),
                "cat": (0.35, cal_cat),
                "xgb": (0.25, cal_xgb),
            },
            "feature_columns": FEATURE_COLUMNS,
            "timeframe": timeframe,
            "horizon": horizon,
            "optimal_threshold_pct": opt_thresh_pct,
            "top_features": top_features,
            "trained_symbols": sorted(train_df["symbol"].unique()),
            "provenance": provenance,
            "holdout_quality": quality,
        }

        model_path = self.get_model_path(timeframe)
        dump_artifact(make_ensemble_portable(artifact), model_path)
        logger.info(
            "تم حفظ النموذج المجمّع الاحترافي (العتبة المثلى: %.2f%%) في: %s",
            opt_thresh_pct,
            model_path,
        )

        return TrainingMetrics(
            timeframe=timeframe,
            total_samples=total_samples,
            train_samples=len(train_df),
            test_samples=len(test_df),
            positive_rate_pct=pos_rate,
            test_accuracy_pct=acc,
            test_precision_pct=prec,
            test_roc_auc=auc,
            best_params=study.best_params,
            top_features=top_features,
            model_path=model_path,
            optimal_threshold_pct=opt_thresh_pct,
        )
