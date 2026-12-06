"""Общие настройки проекта: пути, признаки, русские названия, константы."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42
PASS_MARK = 10          # итоговая оценка ниже 10 из 20 — предмет не сдан (португальская шкала 0–20)

# Признаки, которыми однозначно описывается ученик в двух исходных файлах (по описанию датасета UCI)
STUDENT_KEY = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
               "Mjob", "Fjob", "reason", "nursery", "internet"]

# Пол ученика сознательно не используется: система подсказывает учителю, кому нужна поддержка,
# и не должна оценивать ученика по полу.
CATEGORICAL = ["subject", "school", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason", "guardian",
               "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]
NUMERIC = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime", "goout",
           "Dalc", "Walc", "health", "absences"]

# Два режима работы: в начале учебного года оценок ещё нет, после 1-го периода известна оценка G1
STAGES = {
    "start": {"title": "Начало года (без оценок)", "features": CATEGORICAL + NUMERIC},
    "mid": {"title": "После 1-го периода (известна оценка G1)", "features": CATEGORICAL + NUMERIC + ["G1"]},
}

SUBJECTS = {"math": "Математика", "por": "Португальский язык"}

# Русские названия признаков и значений — для интерфейса и отчётов
LABELS = {
    "subject": "Предмет", "school": "Школа", "sex": "Пол", "age": "Возраст", "address": "Место жительства",
    "famsize": "Размер семьи", "Pstatus": "Родители живут", "Medu": "Образование матери", "Fedu": "Образование отца",
    "Mjob": "Работа матери", "Fjob": "Работа отца", "reason": "Причина выбора школы", "guardian": "Опекун",
    "traveltime": "Дорога до школы", "studytime": "Самоподготовка в неделю", "failures": "Неудачи в прошлых классах",
    "schoolsup": "Доп. поддержка в школе", "famsup": "Поддержка семьи в учёбе", "paid": "Платные занятия по предмету",
    "activities": "Внеучебные занятия", "nursery": "Посещал детский сад", "higher": "Хочет получить высшее образование",
    "internet": "Интернет дома", "romantic": "Романтические отношения", "famrel": "Отношения в семье",
    "freetime": "Свободное время", "goout": "Прогулки с друзьями", "Dalc": "Алкоголь в будни",
    "Walc": "Алкоголь в выходные", "health": "Здоровье", "absences": "Пропуски занятий", "G1": "Оценка за 1-й период",
    "G2": "Оценка за 2-й период", "G3": "Итоговая оценка",
}

CHOICES = {
    "subject": {"math": "Математика", "por": "Португальский язык"},
    "school": {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"},
    "sex": {"F": "Женский", "M": "Мужской"},
    "address": {"U": "Город", "R": "Сельская местность"},
    "famsize": {"LE3": "3 человека и меньше", "GT3": "Больше 3 человек"},
    "Pstatus": {"T": "Вместе", "A": "Раздельно"},
    "Mjob": {"teacher": "Учитель", "health": "Медицина", "services": "Госслужба", "at_home": "Дома", "other": "Другое"},
    "Fjob": {"teacher": "Учитель", "health": "Медицина", "services": "Госслужба", "at_home": "Дома", "other": "Другое"},
    "reason": {"home": "Близко к дому", "reputation": "Репутация", "course": "Программа обучения", "other": "Другое"},
    "guardian": {"mother": "Мать", "father": "Отец", "other": "Другой"},
    **{c: {"yes": "Да", "no": "Нет"} for c in ["schoolsup", "famsup", "paid", "activities", "nursery", "higher",
                                              "internet", "romantic"]},
}

SCALES = {
    "Medu": {0: "нет", 1: "начальное (4 кл.)", 2: "5–9 кл.", 3: "среднее", 4: "высшее"},
    "Fedu": {0: "нет", 1: "начальное (4 кл.)", 2: "5–9 кл.", 3: "среднее", 4: "высшее"},
    "traveltime": {1: "< 15 мин", 2: "15–30 мин", 3: "30–60 мин", 4: "> 1 часа"},
    "studytime": {1: "< 2 ч", 2: "2–5 ч", 3: "5–10 ч", 4: "> 10 ч"},
    "failures": {0: "0", 1: "1", 2: "2", 3: "3 и больше"},
    **{c: {1: "1 — очень низко", 2: "2", 3: "3", 4: "4", 5: "5 — очень высоко"}
       for c in ["famrel", "freetime", "goout", "Dalc", "Walc", "health"]},
}

# Признаки, на которые учитель/школа/семья могут повлиять, — по ним формулируются рекомендации
ACTIONABLE = ["studytime", "absences", "failures", "schoolsup", "famsup", "paid", "activities", "higher", "internet",
              "goout", "Dalc", "Walc", "freetime", "health", "famrel", "romantic", "traveltime", "G1"]

# Поведенческие признаки для выделения профилей учеников (кластеризация)
PROFILE_FEATURES = ["studytime", "failures", "absences", "goout", "freetime", "Dalc", "Walc", "health", "famrel"]
