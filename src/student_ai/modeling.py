"""Обучение и оценка моделей: риск неуспеваемости (классификация) и итоговая оценка (регрессия)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score, mean_absolute_error,
                             precision_recall_curve, precision_score, r2_score, recall_score, roc_auc_score, roc_curve,
                             root_mean_squared_error, silhouette_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL, NUMERIC, PROFILE_FEATURES, RANDOM_STATE, STAGES

TARGET_RECALL = 0.80     # учителю важно не пропустить ученика, которому нужна помощь
HIGH_RISK = 0.50         # «высокий риск»: провал вероятнее успеха


def preprocessor(features: list[str]) -> ColumnTransformer:
    cat = [c for c in features if c in CATEGORICAL]
    num = [c for c in features if c not in CATEGORICAL]
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat),
                              ("num", StandardScaler(), num)])


def classifier_candidates() -> dict:
    # Классы не перевзвешиваются: так вероятности остаются близкими к реальным частотам,
    # а дисбаланс классов учитывается выбором порога (полнота не ниже TARGET_RECALL).
    return {
        "Логистическая регрессия": (LogisticRegression(max_iter=5000),
                                    {"model__C": [0.03, 0.1, 0.3, 1]}),
        "Random Forest": (RandomForestClassifier(n_estimators=400, random_state=RANDOM_STATE),
                          {"model__min_samples_leaf": [2, 5, 10], "model__max_features": ["sqrt", 0.5]}),
        "Градиентный бустинг": (HistGradientBoostingClassifier(random_state=RANDOM_STATE),
                                {"model__max_depth": [2, 3], "model__learning_rate": [0.03, 0.1],
                                 "model__max_iter": [100, 300]}),
    }


def regressor_candidates() -> dict:
    return {
        "Ridge-регрессия": (Ridge(), {"model__alpha": [1, 3, 10, 30]}),
        "Random Forest": (RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE),
                          {"model__min_samples_leaf": [2, 5, 10], "model__max_features": ["sqrt", 0.5]}),
        "Градиентный бустинг": (HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                                {"model__max_depth": [2, 3], "model__learning_rate": [0.03, 0.1],
                                 "model__max_iter": [100, 300]}),
    }


def split_by_student(data: pd.DataFrame, test_size: float = 0.2):
    """Тест — 20 % учеников целиком: оценки одного ученика по двум предметам не попадают в обе части."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_STATE)
    tr, te = next(gss.split(data, groups=data["student_id"]))
    return data.iloc[tr].reset_index(drop=True), data.iloc[te].reset_index(drop=True)


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Порог: наибольшая точность при полноте ≥ TARGET_RECALL (по out-of-fold прогнозам обучающей выборки)."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = rec[:-1] >= TARGET_RECALL
    if not ok.any():
        return 0.5
    return float(thr[ok][np.argmax(prec[:-1][ok])])


def classification_report(y, p, thr) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "F1": f1_score(y, pred), "порог": thr, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def regression_report(y, pred) -> dict:
    return {"MAE": mean_absolute_error(y, pred), "RMSE": root_mean_squared_error(y, pred), "R²": r2_score(y, pred),
            "доля ошибок ≤ 2 баллов": float(np.mean(np.abs(np.asarray(y) - pred) <= 2))}


def train_stage(stage: str, train: pd.DataFrame, test: pd.DataFrame, log=print) -> dict:
    """Обучает модели одного режима (начало года / после 1-го периода), выбирает лучшие по кросс-валидации."""
    features = STAGES[stage]["features"]
    groups = train["student_id"]
    cv = GroupKFold(n_splits=5)
    result = {"features": features, "classifiers": {}, "regressors": {}}

    # --- классификация: риск неуспеваемости
    best_auc = -1
    for name, (est, grid) in classifier_candidates().items():
        pipe = Pipeline([("prep", preprocessor(features)), ("model", est)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1).fit(train[features], train["risk"], groups=groups)
        oof = cross_val_predict(gs.best_estimator_, train[features], train["risk"], groups=groups, cv=cv,
                                method="predict_proba", n_jobs=-1)[:, 1]
        thr = choose_threshold(train["risk"].values, oof)
        p_test = gs.best_estimator_.predict_proba(test[features])[:, 1]
        rep = classification_report(test["risk"].values, p_test, thr)
        rep["CV ROC-AUC"] = gs.best_score_
        rep["параметры"] = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        result["classifiers"][name] = {"model": gs.best_estimator_, "threshold": thr, "report": rep, "p_test": p_test}
        log(f"  [{stage}] {name}: CV ROC-AUC {gs.best_score_:.3f}, тест ROC-AUC {rep['ROC-AUC']:.3f}, "
            f"recall {rep['recall']:.2f}, precision {rep['precision']:.2f}")
        if gs.best_score_ > best_auc:
            best_auc, result["best_classifier"] = gs.best_score_, name

    # --- регрессия: итоговая оценка
    best_mae = np.inf
    for name, (est, grid) in regressor_candidates().items():
        pipe = Pipeline([("prep", preprocessor(features)), ("model", est)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1).fit(
            train[features], train["G3"], groups=groups)
        oof = cross_val_predict(gs.best_estimator_, train[features], train["G3"], groups=groups, cv=cv, n_jobs=-1)
        pred = gs.best_estimator_.predict(test[features])
        rep = regression_report(test["G3"].values, pred)
        rep["CV MAE"] = -gs.best_score_
        rep["параметры"] = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        # «Коридор» прогноза: 10-й и 90-й процентили ошибок на out-of-fold прогнозах
        resid = train["G3"].values - oof
        result["regressors"][name] = {"model": gs.best_estimator_, "report": rep, "pred_test": pred,
                                      "interval": (float(np.quantile(resid, 0.1)), float(np.quantile(resid, 0.9)))}
        log(f"  [{stage}] {name}: CV MAE {-gs.best_score_:.2f}, тест MAE {rep['MAE']:.2f}, R² {rep['R²']:.3f}")
        if -gs.best_score_ < best_mae:
            best_mae, result["best_regressor"] = -gs.best_score_, name

    # --- интерпретируемая модель для объяснений (логистическая регрессия всегда обучается и сохраняется)
    result["explainer"] = result["classifiers"]["Логистическая регрессия"]["model"]
    best = result["classifiers"][result["best_classifier"]]
    fpr, tpr, _ = roc_curve(test["risk"], best["p_test"])
    result["roc_curves"] = {name: roc_curve(test["risk"], c["p_test"])[:2] for name, c in result["classifiers"].items()}
    result["best_roc"] = (fpr, tpr)
    return result


def fit_profiles(data: pd.DataFrame, k_range=range(3, 7)) -> dict:
    """Профили учеников по учебному поведению (K-Means). Один ученик — одна строка (без дублей по предметам)."""
    students = data.drop_duplicates("student_id")
    scaler = StandardScaler().fit(students[PROFILE_FEATURES])
    X = scaler.transform(students[PROFILE_FEATURES])
    scores = {k: silhouette_score(X, KMeans(k, n_init=30, random_state=RANDOM_STATE).fit_predict(X)) for k in k_range}
    return {"scaler": scaler, "silhouette": scores, "X": X, "students": students}
