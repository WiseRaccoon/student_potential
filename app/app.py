"""Точка входа веб-приложения «Потенциал ученика».

Запуск из папки проекта:
    streamlit run app/app.py
"""
import streamlit as st

st.set_page_config(page_title="Потенциал ученика", page_icon="🎓", layout="wide")

pages = st.navigation({
    "": [st.Page("views/home.py", title="Главная", icon=":material/home:", default=True)],
    "Работа с учениками": [
        st.Page("views/student.py", title="Анализ ученика", icon=":material/person:"),
        st.Page("views/class_list.py", title="Анализ класса", icon=":material/groups:"),
    ],
    "Результаты исследования": [
        st.Page("views/data_view.py", title="Данные", icon=":material/table_chart:"),
        st.Page("views/models_view.py", title="Модели и метрики", icon=":material/insights:"),
        st.Page("views/profiles.py", title="Профили учеников", icon=":material/category:"),
    ],
})
pages.run()
