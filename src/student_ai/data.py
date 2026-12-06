"""Загрузка и подготовка данных UCI Student Performance, проверка загружаемых пользователем таблиц."""
from __future__ import annotations

import io

import pandas as pd

from .config import CATEGORICAL, CHOICES, DATA_RAW, NUMERIC, PASS_MARK, SCALES, STUDENT_KEY

RAW_COLUMNS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason",
               "guardian", "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid", "activities", "nursery",
               "higher", "internet", "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
               "G1", "G2", "G3"]


def load_students() -> pd.DataFrame:
    """Объединяет два файла (математика и португальский язык) в одну таблицу «ученик × предмет».

    Добавляет:
      student_id — номер ученика (один ученик может встречаться в обоих предметах);
      risk       — 1, если итоговая оценка G3 ниже проходного балла (предмет не сдан).
    """
    parts = []
    for subject, file in (("math", "student-mat.csv"), ("por", "student-por.csv")):
        df = pd.read_csv(DATA_RAW / file, sep=";")
        df.insert(0, "subject", subject)
        parts.append(df)
    data = pd.concat(parts, ignore_index=True)
    data["student_id"] = data.groupby(STUDENT_KEY).ngroup()
    data["risk"] = (data["G3"] < PASS_MARK).astype(int)
    return data


def default_student() -> dict:
    """Типичный ученик (мода / медиана по выборке) — значения по умолчанию для формы ввода."""
    data = load_students()
    values = {}
    for col in CATEGORICAL + ["sex"]:
        values[col] = data[col].mode()[0]
    for col in NUMERIC + ["G1"]:
        values[col] = int(data[col].median())
    return values


def read_uploaded_table(file_bytes: bytes) -> pd.DataFrame:
    """Читает CSV, загруженный учителем: разделитель «;» (как в исходных данных) или «,»."""
    text = file_bytes.decode("utf-8-sig")
    sep = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [c.strip() for c in df.columns]
    return df


def validate_table(df: pd.DataFrame, need_g1: bool) -> tuple[pd.DataFrame, list[str]]:
    """Проверяет таблицу учеников: наличие колонок и допустимые значения. Возвращает очищенную таблицу и список проблем."""
    problems = []
    required = CATEGORICAL + NUMERIC + (["G1"] if need_g1 else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        return df, [f"Нет обязательных колонок: {', '.join(missing)}"]
    df = df.copy()
    for col in CATEGORICAL:
        df[col] = df[col].astype(str).str.strip().str.strip('"')
        bad = ~df[col].isin(CHOICES[col].keys())
        if bad.any():
            problems.append(f"Колонка «{col}»: недопустимые значения {sorted(df.loc[bad, col].unique())[:5]} "
                            f"(допустимо: {', '.join(CHOICES[col])}) — строки исключены")
            df = df[~bad]
    for col in NUMERIC + (["G1"] if need_g1 else []):
        df[col] = pd.to_numeric(df[col].astype(str).str.strip('"'), errors="coerce")
        lo, hi = numeric_range(col)
        bad = df[col].isna() | (df[col] < lo) | (df[col] > hi)
        if bad.any():
            problems.append(f"Колонка «{col}»: {int(bad.sum())} значений вне диапазона {lo}–{hi} — строки исключены")
            df = df[~bad]
    return df.reset_index(drop=True), problems


def numeric_range(col: str) -> tuple[int, int]:
    if col in SCALES:
        keys = list(SCALES[col])
        return min(keys), max(keys)
    return {"age": (13, 22), "absences": (0, 93), "G1": (0, 20), "G2": (0, 20), "G3": (0, 20)}[col]
