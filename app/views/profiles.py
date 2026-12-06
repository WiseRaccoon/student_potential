import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import load_bundle
from student_ai.config import LABELS, PROFILE_FEATURES
from student_ai.explain import PROFILE_ADVICE, assign_profile

bundle = load_bundle()
pm = bundle["profiles"]
ref = bundle["reference"]

st.title("Профили учеников")
st.markdown("""
Ученики разделены на группы по **учебному поведению** (без оценок): самоподготовка, неудачи в прошлом, пропуски, досуг,
алкоголь, здоровье, отношения в семье. Метод — **K-Means** на стандартизованных признаках, 4 кластера; названия даны по
отличительным чертам центров кластеров. Профиль помогает выбрать **метод работы** с учеником, риск — **срочность**.
""")

students = ref.drop_duplicates("student_id").copy()
students["профиль"] = assign_profile(pm, students)
risk = ref.groupby("student_id")["risk"].max()
students["risk"] = students["student_id"].map(risk)

summary = students.groupby("профиль").agg(учеников=("student_id", "size"), доля_риска=("risk", "mean"),
                                          средняя_оценка=("G3", "mean")).reset_index()
summary["рекомендация"] = summary["профиль"].map(PROFILE_ADVICE)
st.dataframe(summary, hide_index=True, width="stretch",
             column_config={"доля_риска": st.column_config.ProgressColumn("доля не сдавших", format="percent",
                                                                           min_value=0, max_value=1),
                            "средняя_оценка": st.column_config.NumberColumn("средняя оценка", format="%.1f"),
                            "рекомендация": st.column_config.TextColumn(width="large")})

centers = pm["centers"].rename(index=pm["names"])
overall = students[PROFILE_FEATURES].mean()
spread = students[PROFILE_FEATURES].std()
z = (centers - overall) / spread
fig = go.Figure()
for name, row in z.iterrows():
    fig.add_trace(go.Scatterpolar(r=list(row) + [row.iloc[0]], theta=[LABELS[c] for c in PROFILE_FEATURES] + [LABELS[PROFILE_FEATURES[0]]],
                                  name=name, fill="toself", opacity=0.55))
fig.update_layout(title="Профили: отклонение от среднего ученика (в стандартных отклонениях)", height=600,
                  polar=dict(radialaxis=dict(range=[-1.5, 3.2], tickfont=dict(size=9)), angularaxis=dict(tickfont=dict(size=11))),
                  margin=dict(l=110, r=110, t=60, b=40),
                  legend=dict(orientation="h", yanchor="top", y=-0.08, xanchor="center", x=0.5))
a, b = st.columns([1.3, 1])
a.plotly_chart(fig, width="stretch")
fig = px.bar(summary, x="профиль", y="доля_риска", color="доля_риска", color_continuous_scale="RdYlGn_r",
             text=summary["доля_риска"].map("{:.0%}".format), title="Доля не сдавших предмет по профилям")
fig.update_layout(coloraxis_showscale=False, yaxis_tickformat=".0%", height=600, yaxis_title="доля не сдавших", xaxis_title="")
b.plotly_chart(fig, width="stretch")

with st.expander("Средние значения признаков по профилям"):
    st.dataframe(centers.rename(columns=LABELS).round(2), width="stretch")
sil = pm["silhouette"]
st.caption("Качество кластеризации (силуэт): " + ", ".join(f"k={k}: {v:.3f}" for k, v in sil.items()) +
           ". Силуэт невысокий: ученики не образуют резко обособленных групп, поэтому профили — это удобная сегментация "
           "для выбора методов работы, а не «типы» учеников. k = 4 выбрано как интерпретируемое разбиение.")
