"""Общие функции веб-приложения: загрузка моделей, прогноз, объяснение, отрисовка карточки ученика."""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from student_ai.config import (CHOICES, LABELS, MODELS_DIR, PASS_MARK, SCALES, STAGES, SUBJECTS)  # noqa: E402
from student_ai.modeling import HIGH_RISK  # noqa: E402
from student_ai.explain import (STRENGTH_TEXT, UNFAVORABLE, assign_profile, contributions, recommendations,  # noqa: E402
                                strengths_weaknesses)

RISK_COLORS = {"Высокий": "#d62728", "Повышенный": "#ff7f0e", "Низкий": "#2ca02c"}


@st.cache_resource(show_spinner="Загрузка моделей…")
def load_bundle() -> dict:
    path = MODELS_DIR / "bundle.joblib"
    if not path.exists():
        st.error("Модели не найдены. Сначала выполните обучение: `python train.py` (см. README.md).")
        st.stop()
    return joblib.load(path)


def stage_info(bundle: dict, stage: str) -> dict:
    s = bundle["stages"][stage]
    clf = s["classifiers"][s["best_classifier"]]
    reg = s["regressors"][s["best_regressor"]]
    return {"features": s["features"], "clf": clf["model"], "threshold": clf["threshold"], "reg": reg["model"],
            "interval": reg["interval"], "explainer": s["explainer"], "clf_name": s["best_classifier"],
            "reg_name": s["best_regressor"]}


def risk_level(p: float, threshold: float) -> str:
    """Низкий — ниже порога тревоги; повышенный — от порога до 50 %; высокий — провал вероятнее успеха."""
    if p >= max(threshold, HIGH_RISK):
        return "Высокий"
    if p >= threshold:
        return "Повышенный"
    return "Низкий"


def predict(bundle: dict, stage: str, df: pd.DataFrame) -> pd.DataFrame:
    """Прогноз для таблицы учеников: вероятность риска, уровень, прогноз оценки, профиль, главные слабые стороны."""
    info = stage_info(bundle, stage)
    X = df[info["features"]]
    out = pd.DataFrame(index=df.index)
    out["p_risk"] = info["clf"].predict_proba(X)[:, 1]
    out["уровень риска"] = [risk_level(p, info["threshold"]) for p in out["p_risk"]]
    out["прогноз оценки"] = np.clip(info["reg"].predict(X), 0, 20)
    out["профиль"] = assign_profile(bundle["profiles"], df)
    contrib = contributions(info["explainer"], X, bundle["reference"][info["features"]])
    weak_list, strong_list, rec_list = [], [], []
    for i in df.index:
        strong, weak = strengths_weaknesses(contrib.loc[i], df.loc[i].to_dict(), top=3)
        weak_list.append(", ".join(LABELS.get(f, f) for f in weak.index) or "—")
        strong_list.append(", ".join(STRENGTH_TEXT.get(f, LABELS.get(f, f)) for f in strong.index) or "—")
        recs = recommendations(weak, out.at[i, "p_risk"], info["threshold"], out.at[i, "профиль"], df.loc[i].to_dict())
        rec_list.append(recs[1] if len(recs) > 1 else recs[0])
    out["слабые стороны"] = weak_list
    out["сильные стороны"] = strong_list
    out["главная рекомендация"] = rec_list
    return out


def option_label(col: str, value) -> str:
    if col in CHOICES:
        return CHOICES[col].get(value, str(value))
    if col in SCALES:
        return SCALES[col].get(value, str(value))
    return str(value)


def gauge(p: float, threshold: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=100 * p, number={"suffix": " %", "font": {"size": 40}},
        title={"text": "Вероятность не сдать предмет"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#333"},
               "steps": [{"range": [0, 100 * threshold], "color": "#d9f0d3"},
                         {"range": [100 * threshold, 100 * max(threshold, HIGH_RISK)], "color": "#fde0c5"},
                         {"range": [100 * max(threshold, HIGH_RISK), 100], "color": "#f8c4c4"}],
               "threshold": {"line": {"color": "#d62728", "width": 3}, "value": 100 * threshold}}))
    fig.update_layout(height=260, margin=dict(l=40, r=45, t=50, b=10))
    return fig


def factors_chart(contrib_row: pd.Series, top: int = 10) -> go.Figure:
    s = contrib_row.drop(labels=["subject"], errors="ignore")
    s = s[s.abs() > 0.02]
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(x=s.values, y=[LABELS.get(f, f) for f in s.index], orientation="h",
                           marker_color=["#d62728" if v > 0 else "#2ca02c" for v in s.values],
                           hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
    fig.update_layout(height=60 + 28 * len(s), margin=dict(l=10, r=10, t=30, b=10),
                      title="Что повышает (красное) и снижает (зелёное) риск",
                      xaxis_title="вклад в риск (логит, относительно среднего ученика)")
    return fig


def student_card(bundle: dict, stage: str, row: pd.DataFrame, show_subjects: bool = True):
    """Полная карточка одного ученика: риск, прогноз оценки, сильные/слабые стороны, предметы, профиль, рекомендации."""
    info = stage_info(bundle, stage)
    X = row[info["features"]]
    p = float(info["clf"].predict_proba(X)[0, 1])
    grade = float(np.clip(info["reg"].predict(X)[0], 0, 20))
    lo, hi = info["interval"]
    level = risk_level(p, info["threshold"])
    profile = assign_profile(bundle["profiles"], row)[0]
    contrib = contributions(info["explainer"], X, bundle["reference"][info["features"]]).iloc[0]
    strong, weak = strengths_weaknesses(contrib, row.iloc[0].to_dict())

    c1, c2, c3 = st.columns([1.2, 1, 1])
    with c1:
        st.plotly_chart(gauge(p, info["threshold"]), width="stretch")
    with c2:
        st.metric("Уровень риска", level)
        st.markdown(f"<span style='color:{RISK_COLORS[level]};font-size:0.9em'>порог тревоги модели: "
                    f"{info['threshold']:.0%}</span>", unsafe_allow_html=True)
        st.markdown(f"Профиль ученика  \n**{profile}**")
    with c3:
        st.metric("Прогноз итоговой оценки", f"{grade:.1f} из 20")
        st.caption(f"Вероятный диапазон: {max(0, grade + lo):.0f}–{min(20, grade + hi):.0f} "
                   f"(80 % учеников в проверке). Проходной балл — {PASS_MARK}.")
        if "G1" in row and stage == "mid":
            delta = grade - float(row["G1"].iloc[0])
            st.metric("Динамика к 1-му периоду", f"{delta:+.1f} балла")

    left, right = st.columns(2)
    with left:
        st.subheader("Сильные стороны")
        if len(strong):
            for f in strong.index:
                st.markdown(f"- **{STRENGTH_TEXT.get(f, LABELS.get(f, f))}** "
                            f"({LABELS.get(f, f)}: {option_label(f, row[f].iloc[0])})")
        else:
            st.markdown("_Выраженных сильных сторон среди учебных и поведенческих факторов нет._")
        st.subheader("Слабые стороны")
        if len(weak):
            for f in weak.index:
                st.markdown(f"- **{LABELS.get(f, f)}**: {option_label(f, row[f].iloc[0])}")
        else:
            st.markdown("_Выраженных факторов риска среди учебных и поведенческих факторов нет._")
        values = row.iloc[0].to_dict()
        signals = [f for f in UNFAVORABLE if f not in ("paid", "activities", "schoolsup")       # это не тревожные сигналы
                   and f in values and f not in weak.index and UNFAVORABLE[f](values[f])]
        if signals:
            st.markdown("**Также обратите внимание** (неблагоприятные значения, которые модель не выделила как главные):  \n" +
                        "; ".join(f"{LABELS.get(f, f)} — {option_label(f, values[f])}" for f in signals))
    with right:
        st.plotly_chart(factors_chart(contrib), width="stretch")
        st.caption("На графике — все факторы модели, включая контекстные (семья, школа). Сильными и слабыми сторонами "
                   "слева считаются только учебные и поведенческие факторы с заметным вкладом.")

    if show_subjects:
        st.subheader("Сравнение предметов")
        subj = {}
        for code, name in SUBJECTS.items():
            alt = row.copy()
            alt["subject"] = code
            subj[name] = (float(info["clf"].predict_proba(alt[info["features"]])[0, 1]),
                          float(np.clip(info["reg"].predict(alt[info["features"]])[0], 0, 20)))
        cols = st.columns(len(subj))
        for col, (name, (pr, gr)) in zip(cols, subj.items()):
            col.metric(name, f"риск {pr:.0%}")
            col.caption(f"прогноз оценки ≈ {gr:.1f} из 20")
        (a, (pa, _)), (b, (pb, _)) = subj.items()
        if abs(pa - pb) >= 0.05:
            weaker = a if pa > pb else b
            st.info(f"При тех же условиях риск выше по предмету «{weaker}» — это зона, где ученику, скорее всего, "
                    "понадобится больше поддержки." + (" Для режима «после 1-го периода» сравнение условное: оценка G1 "
                                                         "взята по текущему предмету." if stage == "mid" else ""))
        else:
            st.caption("По двум предметам прогноз практически одинаковый.")

    st.subheader("Рекомендации учителю")
    for r in recommendations(weak, p, info["threshold"], profile, row.iloc[0].to_dict()):
        st.markdown(f"- {r}")
    return p, grade


def stage_selector(key: str = "stage", default: str = "mid") -> str:
    return st.radio("Когда делается прогноз", list(STAGES), index=list(STAGES).index(default),
                    format_func=lambda s: STAGES[s]["title"], horizontal=True, key=key)
