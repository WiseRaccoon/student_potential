import numpy as np
import pandas as pd
import streamlit as st

from common import load_bundle, option_label, risk_level, stage_info, stage_selector, student_card
from student_ai.config import CATEGORICAL, CHOICES, LABELS, NUMERIC, SCALES, STAGES

bundle = load_bundle()
ref = bundle["reference"]
test = bundle["test"]

st.title("Анализ ученика")
st.caption("Заполните анкету ученика. Прогноз пересчитывается сразу после изменения любого поля.")

stage = stage_selector()
FIELDS = STAGES["mid"]["features"] + ["sex"]


def typical() -> dict:
    v = {c: ref[c].mode()[0] for c in CATEGORICAL + ["sex"]}
    v.update({c: int(ref[c].median()) for c in NUMERIC + ["G1"]})
    return v


def fill_form():
    choice = st.session_state["source"]
    if choice == "Типичный ученик":
        values = typical()
    else:
        sid = int(choice.split("№")[1].split(" ")[0])
        subj = "math" if "математика" in choice else "por"
        values = test[(test["student_id"] == sid) & (test["subject"] == subj)].iloc[0].to_dict()
    for c in FIELDS:
        st.session_state[f"f_{c}"] = values[c]


examples = ["Типичный ученик"] + [
    f"Тестовый ученик №{r.student_id} ({'математика' if r.subject == 'math' else 'португальский'}, факт. итог {r.G3})"
    for r in test.sort_values(["G3", "student_id"]).iloc[::7].itertuples()]
if "f_subject" not in st.session_state:          # первый запуск страницы: анкета типичного ученика
    st.session_state["source"] = "Типичный ученик"
    fill_form()
# Streamlit удаляет значение виджета, который не был показан в проходе (оценка G1 скрыта в режиме «начало года»).
# Повторное присваивание сохраняет значения анкеты при переключении режимов.
for _c in FIELDS:
    if f"f_{_c}" in st.session_state:
        st.session_state[f"f_{_c}"] = st.session_state[f"f_{_c}"]
st.selectbox("Исходные данные анкеты", examples, key="source", on_change=fill_form,
             help="Ученики тестовой выборки не участвовали в обучении: для них можно сравнить прогноз с фактической оценкой.")


def field(col, container):
    key = f"f_{col}"
    if col in CHOICES:
        opts = list(CHOICES[col])
        return container.selectbox(LABELS[col], opts, format_func=lambda v, c=col: option_label(c, v), key=key)
    if col in SCALES:
        opts = list(SCALES[col])
        st.session_state[key] = int(st.session_state[key])
        return container.select_slider(LABELS[col], opts, format_func=lambda v, c=col: option_label(c, v), key=key)
    if col == "age":
        st.session_state[key] = int(st.session_state[key])
        return container.number_input(LABELS[col], 14, 22, step=1, key=key)
    if col == "absences":
        st.session_state[key] = int(st.session_state[key])
        return container.number_input(LABELS[col] + " (за год, уроков)", 0, 93, step=1, key=key)
    if col == "G1":
        st.session_state[key] = int(st.session_state[key])
        return container.slider(LABELS[col] + " (0–20)", 0, 20, key=key)


GROUPS = {
    "Учёба": ["subject", "school", "studytime", "failures", "absences", "schoolsup", "paid", "higher", "G1"],
    "Семья": ["famsize", "Pstatus", "guardian", "Medu", "Fedu", "Mjob", "Fjob", "famsup", "famrel"],
    "Досуг и здоровье": ["activities", "freetime", "goout", "romantic", "Dalc", "Walc", "health"],
    "Прочее": ["sex", "age", "address", "traveltime", "internet", "nursery", "reason"],
}
values = {}
with st.expander("Анкета ученика", expanded=True):
    tabs = st.tabs(list(GROUPS))
    for tab, cols in zip(tabs, GROUPS.values()):
        grid = tab.columns(3)
        for i, c in enumerate(cols):
            if c == "G1" and stage == "start":
                grid[i % 3].caption("Оценка за 1-й период в режиме «начало года» не используется.")
                values[c] = st.session_state["f_G1"]
                continue
            values[c] = field(c, grid[i % 3])
    st.caption("Пол указывается только для полноты анкеты и в модели не используется.")

row = pd.DataFrame([values])
st.divider()
p, grade = student_card(bundle, stage, row)

src = st.session_state["source"]
if src != "Типичный ученик":
    fact = int(src.split("факт. итог ")[1].rstrip(")"))
    st.success(f"Проверка: фактическая итоговая оценка этого ученика — **{fact}**, прогноз — **{grade:.1f}**; "
               f"ученик {'не сдал' if fact < 10 else 'сдал'} предмет.")

# ---------------------------------------------------------------- «что если»
st.divider()
st.subheader("Что если: потенциал ученика")
st.caption("Измените факторы, на которые можно повлиять, и посмотрите, как изменится прогноз. "
           "Это оценка модели «при прочих равных», а не гарантия результата.")
info = stage_info(bundle, stage)
# ключи виджетов зависят от анкеты: при выборе другого ученика блок «что если» начинается с его значений
tag = str(abs(hash(tuple(row.iloc[0].astype(str)))) % 10**8)
w = st.columns(4)
what = row.copy()
what["studytime"] = w[0].select_slider("Самоподготовка", list(SCALES["studytime"]), value=int(row["studytime"][0]),
                                       format_func=lambda v: SCALES["studytime"][v], key="w_study_" + tag)
what["absences"] = w[1].number_input("Пропуски", 0, 93, value=int(row["absences"][0]), key="w_abs_" + tag)
what["goout"] = w[2].select_slider("Прогулки с друзьями", [1, 2, 3, 4, 5], value=int(row["goout"][0]), key="w_go_" + tag)
what["higher"] = w[3].selectbox("Хочет в вуз", ["yes", "no"], index=["yes", "no"].index(row["higher"][0]),
                                format_func=lambda v: CHOICES["higher"][v], key="w_high_" + tag)
w2 = st.columns(4)
what["famsup"] = w2[0].selectbox("Поддержка семьи", ["yes", "no"], index=["yes", "no"].index(row["famsup"][0]),
                                 format_func=lambda v: CHOICES["famsup"][v], key="w_fam_" + tag)
what["Walc"] = w2[1].select_slider("Алкоголь в выходные", [1, 2, 3, 4, 5], value=int(row["Walc"][0]), key="w_walc_" + tag)
what["internet"] = w2[2].selectbox("Интернет дома", ["yes", "no"], index=["yes", "no"].index(row["internet"][0]),
                                   format_func=lambda v: CHOICES["internet"][v], key="w_net_" + tag)
if stage == "mid":
    what["G1"] = w2[3].slider("Оценка за 1-й период", 0, 20, value=int(row["G1"][0]), key="w_g1_" + tag)

p2 = float(info["clf"].predict_proba(what[info["features"]])[0, 1])
g2 = float(np.clip(info["reg"].predict(what[info["features"]])[0], 0, 20))
r1, r2, r3 = st.columns(3)
r1.metric("Риск при изменениях", f"{p2:.0%}", f"{100 * (p2 - p):+.0f} п. п.", delta_color="inverse")
r2.metric("Прогноз оценки", f"{g2:.1f}", f"{g2 - grade:+.1f}")
r3.metric("Уровень риска", risk_level(p2, info["threshold"]))
