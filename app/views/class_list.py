import pandas as pd
import plotly.express as px
import streamlit as st

from common import RISK_COLORS, load_bundle, predict, stage_selector, student_card
from student_ai.config import CATEGORICAL, NUMERIC, ROOT, SUBJECTS
from student_ai.data import read_uploaded_table, validate_table

bundle = load_bundle()

st.title("Анализ класса")
st.markdown("""
Загрузите таблицу учеников в формате CSV — приложение рассчитает для каждого риск неуспеваемости, прогноз итоговой оценки,
профиль, сильные и слабые стороны и главную рекомендацию. Результат можно отсортировать и скачать.
""")

with st.expander("Формат файла"):
    st.markdown(f"""
Колонки — как в исходных данных UCI Student Performance (разделитель `;` или `,`), одна строка — один ученик:
`subject` (`math` / `por`), {", ".join(f"`{c}`" for c in CATEGORICAL if c != "subject")},
{", ".join(f"`{c}`" for c in NUMERIC)}; для режима «после 1-го периода» — ещё `G1` (оценка 0–20).
Колонка `name` (имя или номер ученика) необязательна. Значения и шкалы описаны в `data/raw/student.txt`.
""")
    st.download_button("Скачать пример файла (25 учеников)", (ROOT / "data" / "demo_class.csv").read_bytes(),
                       "demo_class.csv", "text/csv")

source = st.radio("Источник данных", ["Пример класса (25 учеников)", "Загрузить свой файл"], horizontal=True)
raw = None
if source.startswith("Пример"):
    raw = pd.read_csv(ROOT / "data" / "demo_class.csv", sep=";")
else:
    up = st.file_uploader("CSV-файл с учениками", type=["csv"])
    if up is not None:
        try:
            raw = read_uploaded_table(up.getvalue())
        except Exception as exc:              # неверная кодировка или структура файла
            st.error(f"Не удалось прочитать файл: {exc}")
if raw is None:
    st.info("Загрузите файл, чтобы получить результаты.")
    st.stop()

has_g1 = "G1" in raw.columns
stage = stage_selector(default="mid" if has_g1 else "start")
if stage == "mid" and not has_g1:
    st.error("В файле нет колонки G1 — для него доступен только режим «Начало года».")
    st.stop()
df, problems = validate_table(raw, need_g1=(stage == "mid"))
for pr in problems:
    st.warning(pr)
if df.empty:
    st.error("После проверки не осталось ни одной корректной строки.")
    st.stop()
if "name" not in df.columns:
    df.insert(0, "name", [f"Ученик {i + 1}" for i in range(len(df))])

res = predict(bundle, stage, df)
table = pd.concat([df[["name", "subject"]].replace({"subject": SUBJECTS}), res], axis=1)
table = table.sort_values("p_risk", ascending=False).reset_index(drop=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Учеников", len(table))
c2.metric("Высокий риск", int((table["уровень риска"] == "Высокий").sum()))
c3.metric("Повышенный риск", int((table["уровень риска"] == "Повышенный").sum()))
c4.metric("Ожидаемо не сдадут", f"≈ {table['p_risk'].sum():.0f}", help="Сумма вероятностей риска по классу")

g1, g2 = st.columns(2)
fig = px.histogram(table, x="прогноз оценки", color="уровень риска", nbins=20, color_discrete_map=RISK_COLORS,
                   title="Прогноз итоговых оценок класса")
fig.add_vline(10, line_dash="dash", annotation_text="проходной балл")
g1.plotly_chart(fig, width="stretch")
prof = table.groupby("профиль").agg(учеников=("name", "size"), риск=("p_risk", "mean")).reset_index()
g2.plotly_chart(px.bar(prof, x="профиль", y="учеников", color="риск", color_continuous_scale="RdYlGn_r",
                       title="Профили учеников в классе (цвет — средний риск)"), width="stretch")

level = st.multiselect("Показать уровни риска", list(RISK_COLORS), default=list(RISK_COLORS))
view = table[table["уровень риска"].isin(level)]
st.dataframe(view.rename(columns={"p_risk": "риск", "name": "ученик", "subject": "предмет"}),
             width="stretch", hide_index=True,
             column_config={"риск": st.column_config.ProgressColumn("риск", format="percent", min_value=0, max_value=1),
                            "прогноз оценки": st.column_config.NumberColumn(format="%.1f"),
                            "главная рекомендация": st.column_config.TextColumn(width="large")})
st.download_button("Скачать результаты (CSV)", table.to_csv(index=False, sep=";").encode("utf-8-sig"),
                   "class_results.csv", "text/csv")

st.divider()
st.subheader("Подробно об ученике")
who = st.selectbox("Ученик", table["ученик" if "ученик" in table else "name"])
student_card(bundle, stage, df[df["name"] == who].iloc[[0]].reset_index(drop=True))
