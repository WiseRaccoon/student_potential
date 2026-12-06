import pandas as pd
import plotly.express as px
import streamlit as st

from common import load_bundle, option_label
from student_ai.config import CATEGORICAL, LABELS, NUMERIC, PASS_MARK, SUBJECTS

bundle = load_bundle()
data = pd.concat([bundle["reference"], bundle["test"][bundle["reference"].columns]], ignore_index=True)
data["предмет"] = data["subject"].map(SUBJECTS)

st.title("Данные")
st.markdown(f"""
**Источник:** [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) —
анкеты и оценки учеников двух средних школ Португалии (2005–2006 учебный год), лицензия CC BY 4.0.
Два файла — по математике и португальскому языку; **{data['student_id'].nunique()} учеников**, из них
**{(data.groupby('student_id')['subject'].nunique() == 2).sum()}** есть в обоих файлах, всего **{len(data)}** записей «ученик × предмет».

**Целевые переменные:** `risk` — итоговая оценка G3 ниже {PASS_MARK} из 20 (предмет не сдан); `G3` — итоговая оценка.
**Признаки (30):** школа, семья, учёба, досуг, здоровье, пропуски; для режима «после 1-го периода» — ещё оценка G1.
""")

c1, c2, c3 = st.columns(3)
c1.metric("Записей", len(data))
c2.metric("Доля неуспевающих", f"{data['risk'].mean():.1%}")
c3.metric("Средняя итоговая оценка", f"{data['G3'].mean():.1f} из 20")

with st.expander("Первые строки таблицы"):
    st.dataframe(data.drop(columns=["предмет"]).head(20), width="stretch")

a, b = st.columns(2)
fig = px.histogram(data, x="G3", color="предмет", barmode="overlay", nbins=21, opacity=0.7,
                   title="Распределение итоговых оценок")
fig.add_vline(PASS_MARK - 0.5, line_dash="dash", annotation_text="проходной балл")
a.plotly_chart(fig, width="stretch")
b.plotly_chart(px.scatter(data, x="G1", y="G3", color="предмет", opacity=0.5, trendline=None,
                          title="Оценка за 1-й период и итоговая оценка"), width="stretch")
st.caption(f"Пики на нуле — ученики, которые не дошли до итоговой аттестации ({(data['G3'] == 0).sum()} записей). "
           "Сильная связь G1 и G3 объясняет, почему прогноз после 1-го периода намного точнее, чем в начале года.")

st.subheader("Связь факторов с риском неуспеваемости")
st.markdown("Выберите фактор — график покажет долю учеников, не сдавших предмет, при каждом его значении.")
factor = st.selectbox("Фактор", [c for c in CATEGORICAL + NUMERIC if c not in ("subject",)] + ["sex"],
                      format_func=lambda c: LABELS.get(c, c), index=(CATEGORICAL + NUMERIC).index("failures") - 1)
col = data[factor]
if factor in ("absences", "age"):
    bins = [-1, 0, 2, 5, 10, 20, 100] if factor == "absences" else [14, 15, 16, 17, 18, 19, 23]
    col = pd.cut(col, bins=bins, right=True).astype(str)
grp = data.assign(_v=col).groupby("_v").agg(доля_риска=("risk", "mean"), учеников=("risk", "size")).reset_index()
grp["значение"] = [option_label(factor, v) for v in grp["_v"]]
fig = px.bar(grp, x="значение", y="доля_риска", text="учеников", title=f"{LABELS.get(factor, factor)}: доля не сдавших предмет",
             labels={"доля_риска": "доля не сдавших", "значение": ""})
fig.add_hline(data["risk"].mean(), line_dash="dot", annotation_text="в среднем")
fig.update_traces(texttemplate="n=%{text}", textposition="outside")
fig.update_yaxes(tickformat=".0%")
fig.update_xaxes(type="category")
st.plotly_chart(fig, width="stretch")

st.subheader("Корреляция числовых факторов с итоговой оценкой")
corr = data[NUMERIC + ["G1", "G3"]].corr()["G3"].drop("G3").sort_values()
fig = px.bar(x=corr.values, y=[LABELS[c] for c in corr.index], orientation="h", color=corr.values,
             color_continuous_scale="RdBu", range_color=(-0.9, 0.9), labels={"x": "корреляция с G3", "y": ""})
fig.update_layout(height=480, coloraxis_showscale=False)
st.plotly_chart(fig, width="stretch")
