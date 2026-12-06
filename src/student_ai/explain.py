"""Объяснение прогноза для ученика: сильные и слабые стороны, профиль, рекомендации учителю."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .config import ACTIONABLE, CATEGORICAL, LABELS, PROFILE_FEATURES, RANDOM_STATE

# ---------------------------------------------------------------- вклад признаков

def contributions(explainer, X: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Вклад каждого исходного признака в логит риска по логистической регрессии.

    Вклад = коэффициент × (значение ученика − среднее значение по обучающей выборке) в пространстве
    преобразованных признаков; для категориальных признаков вклады фиктивных переменных суммируются.
    Положительный вклад повышает риск (слабая сторона), отрицательный — снижает (сильная сторона).
    """
    prep, model = explainer.named_steps["prep"], explainer.named_steps["model"]
    names = prep.get_feature_names_out()
    Z = prep.transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    Zref = prep.transform(reference)
    Zref = Zref.toarray() if hasattr(Zref, "toarray") else Zref
    contrib = (Z - Zref.mean(axis=0)) * model.coef_[0]
    source = [n.split("__", 1)[1] for n in names]
    source = [next((c for c in CATEGORICAL if s == c or s.startswith(c + "_")), s) for s in source]
    df = pd.DataFrame(contrib, columns=source, index=X.index)
    return df.T.groupby(level=0).sum().T


def strengths_weaknesses(contrib_row: pd.Series, values: dict, top: int = 4) -> tuple[pd.Series, pd.Series]:
    """Сильные (снижают риск) и слабые (повышают риск) стороны ученика.

    Учитываются только учебные и поведенческие факторы, на которые можно повлиять (UNFAVORABLE / FAVORABLE).
    Фактор попадает в сильные стороны, если он снижает риск И его значение благоприятно; в слабые — если повышает риск
    И значение неблагоприятно. Так исключаются «нелогичные» частные эффекты модели (например, когда при прочих равных
    коэффициент при здоровье оказывается положительным) — учителю показываются только содержательно верные выводы.
    """
    s = contrib_row[[f for f in contrib_row.index if f in UNFAVORABLE]]
    weak = s[[f for f in s.index if s[f] > 0.1 and UNFAVORABLE[f](values[f])]].sort_values(ascending=False).head(top)
    strong = s[[f for f in s.index if s[f] < -0.1 and FAVORABLE[f](values[f])]].sort_values().head(top)
    return strong, weak


# ---------------------------------------------------------------- рекомендации

RECOMMENDATIONS = {
    "G1": "Низкая оценка за 1-й период: провести диагностику пробелов по пройденным темам, дать индивидуальные задания "
          "базового уровня с быстрой обратной связью, проверить прогресс через 2–3 недели.",
    "failures": "Неудачи в прошлых классах: выявить пробелы в базовых темах, назначить повторение и дополнительные "
                "занятия; ставить посильные промежуточные цели.",
    "absences": "Много пропусков: выяснить причины вместе с родителями, контролировать посещаемость, "
                "выдавать материалы пропущенных тем и короткие задания на их закрепление.",
    "studytime": "Мало самостоятельной работы: составить индивидуальный план домашних заданий — короткие ежедневные "
                 "задания вместо редких больших; научить планировать время.",
    "higher": "Нет планов на высшее образование: профориентационная беседа, показать практическую пользу предмета, "
              "задания на реальных примерах.",
    "goout": "Много времени вне учёбы: беседа классного руководителя, вовлечь во внеурочные проекты по предмету.",
    "Dalc": "Признаки рискованного поведения (алкоголь в будни): деликатно привлечь школьного психолога и родителей.",
    "Walc": "Признаки рискованного поведения (алкоголь в выходные): беседа с психологом, работа с родителями.",
    "famrel": "Напряжённые отношения в семье: учитывать при общении, при необходимости — консультация школьного психолога.",
    "health": "Проблемы со здоровьем: гибкий график сдачи работ, материалы для самостоятельного изучения.",
    "internet": "Нет интернета дома: печатные материалы, доступ к компьютерному классу школы после уроков.",
    "famsup": "Нет поддержки семьи в учёбе: встреча с родителями — рассказать, как помогать ребёнку с учёбой дома.",
    "schoolsup": "Уже получает дополнительную поддержку в школе, но риск остаётся: оценить её эффективность, "
                 "сменить формат (индивидуально вместо группы).",
    "paid": "Платные занятия не дают эффекта: согласовать программу репетитора с программой урока.",
    "activities": "Внеучебная нагрузка: помочь сбалансировать время на учёбу и кружки.",
    "freetime": "Много свободного времени без структуры: предложить кружок или проект по предмету.",
    "romantic": "Личные обстоятельства могут отвлекать от учёбы: поддерживающая беседа, помощь в планировании.",
    "traveltime": "Долгая дорога до школы: учитывать при назначении дополнительных занятий, онлайн-консультации.",
}

STRENGTH_TEXT = {
    "G1": "хорошая оценка за 1-й период", "failures": "нет неудач в прошлых классах", "absences": "мало пропусков",
    "studytime": "регулярная самоподготовка", "higher": "мотивирован получить высшее образование",
    "goout": "сбалансированный досуг", "Dalc": "нет рискованного поведения", "Walc": "нет рискованного поведения",
    "famrel": "благополучные отношения в семье", "health": "хорошее здоровье", "internet": "есть интернет дома",
    "famsup": "поддержка семьи в учёбе", "schoolsup": "не нуждался в дополнительной поддержке",
    "paid": "посещает дополнительные занятия", "activities": "занимается внеучебной деятельностью",
    "freetime": "умеренное количество свободного времени", "romantic": "ничто не отвлекает от учёбы",
    "traveltime": "школа близко к дому", "Medu": "образованная семья (мать)", "Fedu": "образованная семья (отец)",
}


# Значение фактора действительно неблагоприятно — только тогда по нему даётся рекомендация
# (вклад «выше среднего» сам по себе не повод: например, оценка 11 из 20 ниже средней, но проходная).
UNFAVORABLE = {
    "G1": lambda v: v < 10, "failures": lambda v: v >= 1, "absences": lambda v: v > 10, "studytime": lambda v: v <= 1,
    "higher": lambda v: v == "no", "goout": lambda v: v >= 4, "Dalc": lambda v: v >= 3, "Walc": lambda v: v >= 4,
    "famrel": lambda v: v <= 2, "health": lambda v: v <= 2, "internet": lambda v: v == "no", "famsup": lambda v: v == "no",
    "schoolsup": lambda v: v == "yes", "paid": lambda v: v == "yes", "activities": lambda v: v == "yes",
    "freetime": lambda v: v >= 4, "romantic": lambda v: v == "yes", "traveltime": lambda v: v >= 3,
}
FAVORABLE = {
    "G1": lambda v: v >= 12, "failures": lambda v: v == 0, "absences": lambda v: v <= 4, "studytime": lambda v: v >= 3,
    "higher": lambda v: v == "yes", "goout": lambda v: v <= 3, "Dalc": lambda v: v <= 1, "Walc": lambda v: v <= 2,
    "famrel": lambda v: v >= 4, "health": lambda v: v >= 4, "internet": lambda v: v == "yes", "famsup": lambda v: v == "yes",
    "schoolsup": lambda v: v == "no", "paid": lambda v: v == "yes", "activities": lambda v: v == "yes",
    "freetime": lambda v: v <= 3, "romantic": lambda v: v == "no", "traveltime": lambda v: v <= 1,
}


def recommendations(weak: pd.Series, risk: float, threshold: float, profile: str | None = None,
                    values: dict | None = None) -> list[str]:
    """Рекомендации учителю: по изменяемым слабым сторонам с неблагоприятным значением, с учётом риска и профиля."""
    recs = []
    if risk >= max(threshold, 0.5):
        recs.append("Высокий риск не сдать предмет: включить ученика в группу индивидуального сопровождения, "
                    "контрольная точка — через 2–3 недели.")
    elif risk >= threshold:
        recs.append("Повышенный риск: регулярно отслеживать текущие оценки и давать адресные задания по слабым темам.")
    else:
        recs.append("Риск низкий: можно предлагать задания повышенной сложности, олимпиадные и проектные задачи, "
                    "привлекать к помощи одноклассникам.")
    for f in weak.index:
        if f not in RECOMMENDATIONS or f not in ACTIONABLE:
            continue
        # «уже получает поддержку» и «платные занятия» имеет смысл обсуждать только при заметном риске
        if f in ("schoolsup", "paid", "activities") and risk < threshold:
            continue
        recs.append(RECOMMENDATIONS[f])
    if profile and profile in PROFILE_ADVICE:
        if profile in ("Стабильные", "Усердные") and risk >= threshold:
            recs.append(f"Профиль «{profile}»: учебное поведение в целом благополучное — причина риска, скорее всего, "
                        "в пробелах по предмету; сосредоточиться на предметной диагностике и адресных заданиях.")
        else:
            recs.append(f"Профиль «{profile}»: {PROFILE_ADVICE[profile]}")
    return recs


# ---------------------------------------------------------------- профили

PROFILE_ADVICE = {
    "Повторяющиеся трудности": "систематическое восполнение пробелов, небольшие посильные шаги, частая обратная связь.",
    "Увлечённые внешкольной жизнью": "работа с мотивацией и режимом дня, контроль посещаемости, вовлечение через проекты.",
    "Усердные": "поддерживать самостоятельную работу, давать задания с постепенным ростом сложности.",
    "Стабильные": "обычный темп; хорошие кандидаты для заданий повышенной сложности и наставничества.",
}


def name_profiles(centers: pd.DataFrame) -> dict[int, str]:
    """Называет кластеры по их центрам (в исходных единицах), а не по номерам — названия устойчивы к перенумерации."""
    names, left = {}, list(centers.index)
    rules = [("Повторяющиеся трудности", "failures", "max"),
             ("Увлечённые внешкольной жизнью", "Walc", "max"),
             ("Усердные", "studytime", "max")]
    for name, col, how in rules:
        c = centers.loc[left, col].idxmax() if how == "max" else centers.loc[left, col].idxmin()
        names[c] = name
        left.remove(c)
    for c in left:
        names[c] = "Стабильные"
    return names


def fit_profile_model(students: pd.DataFrame, scaler, k: int = 4) -> dict:
    X = scaler.transform(students[PROFILE_FEATURES])
    km = KMeans(k, n_init=30, random_state=RANDOM_STATE).fit(X)
    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=PROFILE_FEATURES)
    return {"kmeans": km, "scaler": scaler, "names": name_profiles(centers), "centers": centers}


def assign_profile(profile_model: dict, X: pd.DataFrame) -> list[str]:
    labels = profile_model["kmeans"].predict(profile_model["scaler"].transform(X[PROFILE_FEATURES]))
    return [profile_model["names"][int(l)] for l in labels]


def feature_label(f: str) -> str:
    return LABELS.get(f, f)
