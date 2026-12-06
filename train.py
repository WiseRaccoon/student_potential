"""Обучение моделей и сохранение артефактов для веб-приложения.

Запуск из папки проекта:
    python train.py

Создаёт:
    models/bundle.joblib                — модели, пороги, профили, справочные данные
    reports/metrics.json                — метрики всех моделей на тестовой выборке
    reports/test_predictions.csv        — прогнозы для тестовых учеников (отчёт на тестовых данных)
    data/demo_class.csv                 — пример таблицы класса для загрузки в приложение
"""
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from student_ai.config import MODELS_DIR, PROFILE_FEATURES, RANDOM_STATE, REPORTS_DIR, ROOT, STAGES  # noqa: E402
from student_ai.data import RAW_COLUMNS, load_students  # noqa: E402
from student_ai.explain import fit_profile_model  # noqa: E402
from student_ai.modeling import fit_profiles, split_by_student, train_stage  # noqa: E402


def main():
    t0 = time.time()
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    data = load_students()
    train, test = split_by_student(data)
    print(f"Данные: {len(data)} записей «ученик × предмет», {data['student_id'].nunique()} учеников, "
          f"доля неуспевающих {data['risk'].mean():.1%}")
    print(f"Обучение: {len(train)} записей ({train['student_id'].nunique()} учеников) | "
          f"тест: {len(test)} записей ({test['student_id'].nunique()} учеников)")

    stages = {}
    for stage in STAGES:
        print(f"Режим «{STAGES[stage]['title']}»")
        stages[stage] = train_stage(stage, train, test)

    # ---- важность признаков лучших моделей: падение ROC-AUC на тесте при перемешивании признака
    for stage, res in stages.items():
        feats = res["features"]
        best = res["classifiers"][res["best_classifier"]]["model"]
        pi = permutation_importance(best, test[feats], test["risk"], scoring="roc_auc", n_repeats=20,
                                    random_state=RANDOM_STATE, n_jobs=-1)
        res["importance"] = pd.DataFrame({"признак": feats, "важность": pi.importances_mean, "std": pi.importances_std}) \
            .sort_values("важность", ascending=False).reset_index(drop=True)

    prof = fit_profiles(train)
    profile_model = fit_profile_model(prof["students"], prof["scaler"], k=4)
    profile_model["silhouette"] = prof["silhouette"]

    # ---- отчёт на тестовых данных
    test_out = test.copy()
    for stage, res in stages.items():
        clf = res["classifiers"][res["best_classifier"]]
        reg = res["regressors"][res["best_regressor"]]
        test_out[f"p_risk_{stage}"] = clf["p_test"]
        test_out[f"risk_pred_{stage}"] = (clf["p_test"] >= clf["threshold"]).astype(int)
        test_out[f"G3_pred_{stage}"] = reg["pred_test"].round(1)
    test_out.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    metrics = {stage: {"best_classifier": res["best_classifier"], "best_regressor": res["best_regressor"],
                       "classifiers": {n: c["report"] for n, c in res["classifiers"].items()},
                       "regressors": {n: r["report"] for n, r in res["regressors"].items()}}
               for stage, res in stages.items()}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=float), "utf-8")

    # ---- пример таблицы класса: ученики из тестовой выборки, без итоговых оценок
    demo = test[test["subject"] == "math"].sample(25, random_state=RANDOM_STATE)
    demo[["subject"] + [c for c in RAW_COLUMNS if c not in ("G2", "G3")]].to_csv(ROOT / "data" / "demo_class.csv",
                                                                                   index=False, sep=";")

    bundle = {"stages": {s: {k: v for k, v in r.items() if k not in ("roc_curves", "best_roc")} for s, r in stages.items()},
              "roc": {s: {n: (list(fpr), list(tpr)) for n, (fpr, tpr) in r["roc_curves"].items()} for s, r in stages.items()},
              "profiles": profile_model, "reference": train, "test": test_out}
    for s in bundle["stages"].values():                       # прогнозы на тесте уже сохранены в test_out
        for c in s["classifiers"].values():
            c.pop("p_test", None)
        for r in s["regressors"].values():
            r.pop("pred_test", None)
    joblib.dump(bundle, MODELS_DIR / "bundle.joblib", compress=3)
    print(f"Готово за {time.time() - t0:.0f} с. Артефакты: models/bundle.joblib, reports/, data/demo_class.csv")


if __name__ == "__main__":
    main()
