import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import load_bundle
from student_ai.config import CHOICES, LABELS, STAGES, SUBJECTS
from student_ai.modeling import TARGET_RECALL

bundle = load_bundle()

st.title("Модели и метрики")
st.markdown(f"""
**Постановка.** Две задачи для двух моментов учебного года:
- **классификация** — риск не сдать предмет (итоговая оценка < 10); главная метрика — ROC-AUC, рабочая точка — порог,
  при котором модель находит не меньше {TARGET_RECALL:.0%} учеников группы риска (полнота важнее: пропустить ученика,
  которому нужна помощь, хуже, чем лишний раз уделить внимание);
- **регрессия** — итоговая оценка (0–20); метрики — MAE, RMSE, R².

**Проверка.** 20 % учеников отложены в тестовую выборку целиком (оба предмета ученика — в одной части). Гиперпараметры
подбирались `GridSearchCV` с 5-кратной кросс-валидацией по группам-ученикам; лучшая модель — по CV на обучающей выборке,
порог — по out-of-fold прогнозам. Все метрики ниже — **на тестовой выборке**.
""")

stage = st.radio("Режим", list(STAGES), format_func=lambda s: STAGES[s]["title"], horizontal=True)
S = bundle["stages"][stage]

st.subheader("Классификация: риск неуспеваемости")
rows = []
for name, c in S["classifiers"].items():
    r = c["report"]
    rows.append({"модель": name + (" (выбрана)" if name == S["best_classifier"] else ""), "CV ROC-AUC": r["CV ROC-AUC"],
                 "ROC-AUC": r["ROC-AUC"], "PR-AUC": r["PR-AUC"], "Brier": r["Brier"], "порог": r["порог"], "recall": r["recall"],
                 "precision": r["precision"], "F1": r["F1"], "accuracy": r["accuracy"],
                 "параметры": ", ".join(f"{k}={v}" for k, v in r["параметры"].items())})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                            ["CV ROC-AUC", "ROC-AUC", "PR-AUC", "Brier", "порог", "recall", "precision", "F1", "accuracy"]})
st.caption("«выбрана» — модель с лучшим CV-результатом, она используется в приложении.")

a, b = st.columns([1.3, 1])
fig = go.Figure()
for name, (fpr, tpr) in bundle["roc"][stage].items():
    auc = S["classifiers"][name]["report"]["ROC-AUC"]
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {auc:.3f})"))
fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="grey"), showlegend=False))
fig.update_layout(title="ROC-кривые (тест)", xaxis_title="доля ложных тревог", yaxis_title="доля найденных учеников группы риска",
                  height=420, legend=dict(x=0.35, y=0.08))
a.plotly_chart(fig, width="stretch")
best = S["classifiers"][S["best_classifier"]]["report"]
cm = np.array([[best["TN"], best["FP"]], [best["FN"], best["TP"]]])
fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                x=["прогноз: сдаст", "прогноз: риск"], y=["факт: сдал", "факт: не сдал"])
fig.update_layout(title=f"Матрица ошибок: {S['best_classifier']}, порог {best['порог']:.2f}", height=420,
                  coloraxis_showscale=False)
b.plotly_chart(fig, width="stretch")
st.markdown(f"""
**Как читать:** из {best['TP'] + best['FN']} учеников теста, не сдавших предмет, модель заранее отметила **{best['TP']}**
(recall {best['recall']:.0%}); из {best['TP'] + best['FP']} отмеченных действительно не сдали **{best['TP']}**
(precision {best['precision']:.0%}). Остальные отмеченные — ученики «на грани», которым дополнительное внимание тоже не помешает.
""")

test_c = bundle["test"]
bins = pd.qcut(test_c[f"p_risk_{stage}"].rank(method="first"), 5, labels=False)
cal = test_c.groupby(bins).agg(прогноз=(f"p_risk_{stage}", "mean"), факт=("risk", "mean"), учеников=("risk", "size"))
fig = go.Figure([go.Scatter(x=cal["прогноз"], y=cal["факт"], mode="lines+markers", name="модель",
                            text=cal["учеников"], hovertemplate="прогноз %{x:.0%}<br>факт %{y:.0%}<br>n=%{text}<extra></extra>"),
                 go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dot", color="grey"), name="идеал")])
fig.update_layout(title="Калибровка: прогнозируемая вероятность и фактическая доля не сдавших (5 групп теста)",
                  xaxis_title="средняя вероятность в группе", yaxis_title="фактическая доля", height=360,
                  xaxis_tickformat=".0%", yaxis_tickformat=".0%")
st.plotly_chart(fig, width="stretch")
st.caption("Вероятности близки к фактическим частотам, поэтому их можно читать буквально: «риск 30 %» означает, что "
           "примерно трое из десяти таких учеников не сдают предмет. Классы при обучении не перевзвешивались именно ради этого.")

st.subheader("Регрессия: итоговая оценка")
rows = []
for name, r in S["regressors"].items():
    rep = r["report"]
    rows.append({"модель": name + (" (выбрана)" if name == S["best_regressor"] else ""), "CV MAE": rep["CV MAE"], "MAE": rep["MAE"],
                 "RMSE": rep["RMSE"], "R²": rep["R²"], "ошибка ≤ 2 баллов": rep["доля ошибок ≤ 2 баллов"],
                 "параметры": ", ".join(f"{k}={v}" for k, v in rep["параметры"].items())})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
             column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["CV MAE", "MAE", "RMSE", "R²"]}
             | {"ошибка ≤ 2 баллов": st.column_config.NumberColumn(format="percent")})

test = bundle["test"].copy()
test["предмет"] = test["subject"].map(SUBJECTS)
c, d = st.columns(2)
fig = px.scatter(test, x="G3", y=f"G3_pred_{stage}", color="предмет", opacity=0.7,
                 labels={"G3": "фактическая оценка", f"G3_pred_{stage}": "прогноз"}, title="Прогноз и факт (тест)")
fig.add_trace(go.Scatter(x=[0, 20], y=[0, 20], mode="lines", line=dict(dash="dot", color="grey"), showlegend=False))
c.plotly_chart(fig, width="stretch")
imp = S["importance"].head(12).iloc[::-1]
fig = px.bar(imp, x="важность", y=[LABELS.get(f, f) for f in imp["признак"]], error_x="std", orientation="h",
             title=f"Важность признаков ({S['best_classifier']})",
             labels={"y": "", "важность": "падение ROC-AUC при перемешивании признака"})
d.plotly_chart(fig, width="stretch")

if stage == "start":
    st.info("В начале года итоговую оценку можно предсказать лишь грубо (R² ≈ 0.15): без текущих оценок анкета объясняет "
            "небольшую часть различий. Поэтому в этом режиме приложение опирается прежде всего на **вероятность риска** — "
            "её модель ранжирует хорошо (ROC-AUC ≈ 0.8).")
else:
    st.info("После 1-го периода главным фактором становится оценка G1, и прогноз оценки становится точным (R² ≈ 0.7). "
            "Большие ошибки — в основном ученики с итоговым нулём (не дошли до аттестации): их предсказать по данным нельзя.")

st.subheader("Коэффициенты интерпретируемой модели (логистическая регрессия)")
st.caption("По ним строятся сильные и слабые стороны ученика. Положительный коэффициент — фактор повышает риск.")
expl = S["explainer"]
coefs = pd.Series(expl.named_steps["model"].coef_[0], index=expl.named_steps["prep"].get_feature_names_out())
def pretty(name: str) -> str:
    """'higher_yes' → 'Хочет получить высшее образование: Да', 'studytime' → 'Самоподготовка в неделю'."""
    for col in sorted(CHOICES, key=len, reverse=True):
        if name.startswith(col + "_"):
            val = name[len(col) + 1:]
            return f"{LABELS.get(col, col)}: {CHOICES[col].get(val, val)}"
    return LABELS.get(name, name)


coefs.index = [pretty(i.split("__", 1)[1]) for i in coefs.index]
top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(15).iloc[::-1]
fig = px.bar(x=top.values, y=top.index, orientation="h", color=top.values > 0,
             color_discrete_map={True: "#d62728", False: "#2ca02c"}, labels={"x": "коэффициент (станд. признаки)", "y": ""})
fig.update_layout(showlegend=False, height=520)
st.plotly_chart(fig, width="stretch")

st.subheader("Отчёт по тестовой выборке")
cols = ["student_id", "предмет", "G1", "G3", f"p_risk_{stage}", f"risk_pred_{stage}", f"G3_pred_{stage}", "risk"]
st.dataframe(test[cols].rename(columns={f"p_risk_{stage}": "вероятность риска", f"risk_pred_{stage}": "прогноз: риск",
                                        f"G3_pred_{stage}": "прогноз оценки", "risk": "факт: не сдал"}),
             hide_index=True, width="stretch", height=320)
st.download_button("Скачать прогнозы для тестовой выборки (CSV)", test.to_csv(index=False).encode("utf-8-sig"),
                   "test_predictions.csv", "text/csv")
