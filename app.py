import io
import random
import re
from datetime import datetime
from typing import Dict, Iterable, List, Tuple

import pandas as pd
import streamlit as st

REQUIRED_FIELDS = [
    "question",
    "correct",
    "wrong1",
    "wrong2",
    "wrong3",
    "competency",
]

COLUMN_ALIASES = {
    "question": ["Вопрос", "Question", "Текст вопроса"],
    "correct": ["Правильный ответ", "Верный ответ", "Correct answer"],
    "wrong1": ["Неправильный ответ 1", "Неверный ответ 1", "Wrong answer 1"],
    "wrong2": ["Неправильный ответ 2", "Неверный ответ 2", "Wrong answer 2"],
    "wrong3": ["Неправильный ответ 3", "Неверный ответ 3", "Wrong answer 3"],
    "competency": ["Компетенция из МК", "Компетенция", "Competency"],
}


def normalize_header(value: str) -> str:
    text = str(value).strip().lower().replace("ё", "е")
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"[^a-zа-я0-9]+", "", text)


def resolve_columns(columns: Iterable[str]) -> Tuple[Dict[str, str], List[str], bool]:
    original = [str(column).strip() for column in columns]
    normalized_to_original: Dict[str, str] = {}
    for column in original:
        normalized_to_original.setdefault(normalize_header(column), column)

    mapping: Dict[str, str] = {}
    unresolved: List[str] = []

    for field in REQUIRED_FIELDS:
        found = None
        for alias in COLUMN_ALIASES[field]:
            alias_key = normalize_header(alias)
            if alias_key in normalized_to_original:
                found = normalized_to_original[alias_key]
                break
        if found is None:
            unresolved.append(field)
        else:
            mapping[field] = found

    fallback_used = False
    if unresolved and len(original) >= len(REQUIRED_FIELDS):
        fallback_used = True
        fallback = dict(zip(REQUIRED_FIELDS, original[: len(REQUIRED_FIELDS)]))
        for field in unresolved:
            mapping[field] = fallback[field]
        unresolved = [field for field in REQUIRED_FIELDS if field not in mapping]

    return mapping, unresolved, fallback_used


def clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def display_file_name(file_name: str) -> str:
    text = str(file_name).strip()
    lower = text.lower()
    if lower.endswith(".xlsx"):
        return text[:-5]
    if lower.endswith(".xls"):
        return text[:-4]
    return text


def parse_uploaded_files(files) -> Tuple[pd.DataFrame, List[str], List[str]]:
    data_frames: List[pd.DataFrame] = []
    errors: List[str] = []
    warnings: List[str] = []

    for file in files:
        try:
            raw = pd.read_excel(file)
        except Exception as exc:
            errors.append(f"{file.name}: не удалось прочитать файл ({exc})")
            continue

        if raw.empty:
            warnings.append(f"{file.name}: файл пустой")
            continue

        raw.columns = [str(column).strip() for column in raw.columns]
        mapping, unresolved, fallback_used = resolve_columns(raw.columns)

        if unresolved:
            errors.append(
                f"{file.name}: не найдены обязательные колонки ({', '.join(unresolved)})"
            )
            continue

        if fallback_used:
            warnings.append(
                f"{file.name}: использованы первые 6 колонок по позиции, потому что имена не совпали"
            )

        table = pd.DataFrame(
            {
                "question": clean_text(raw[mapping["question"]]),
                "correct": clean_text(raw[mapping["correct"]]),
                "wrong1": clean_text(raw[mapping["wrong1"]]),
                "wrong2": clean_text(raw[mapping["wrong2"]]),
                "wrong3": clean_text(raw[mapping["wrong3"]]),
                "competency": clean_text(raw[mapping["competency"]]),
            }
        )

        table["competency"] = table["competency"].replace("", "Без компетенции")
        table["source_file"] = file.name

        table = table[(table["question"] != "") & (table["correct"] != "")]
        has_wrong = (
            (table["wrong1"] != "") | (table["wrong2"] != "") | (table["wrong3"] != "")
        )
        table = table[has_wrong]

        if table.empty:
            warnings.append(f"{file.name}: после очистки не осталось валидных строк")
            continue

        data_frames.append(table)

    if not data_frames:
        empty = pd.DataFrame(
            columns=[
                "question",
                "correct",
                "wrong1",
                "wrong2",
                "wrong3",
                "competency",
                "source_file",
            ]
        )
        return empty, errors, warnings

    merged = pd.concat(data_frames, ignore_index=True)
    return merged, errors, warnings


def build_options(row: pd.Series, rng: random.Random) -> List[Dict[str, object]]:
    options: List[Dict[str, object]] = []
    seen = set()

    for text, is_correct in [
        (row["correct"], True),
        (row["wrong1"], False),
        (row["wrong2"], False),
        (row["wrong3"], False),
    ]:
        value = str(text).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        options.append({"text": value, "is_correct": is_correct})

    rng.shuffle(options)
    return options


def build_questions(pool: pd.DataFrame, count: int) -> List[Dict[str, object]]:
    sampled = pool.sample(n=min(count, len(pool))).reset_index(drop=True)
    rng = random.Random()
    questions: List[Dict[str, object]] = []

    for _, row in sampled.iterrows():
        options = build_options(row, rng)
        if len(options) < 2:
            continue

        questions.append(
            {
                "question": row["question"],
                "correct": row["correct"],
                # В интерфейсе "компетенция" = имя исходного файла.
                "competency": row["source_file"],
                "source_file": row["source_file"],
                "options": options,
            }
        )

    return questions


def clone_question(question: Dict[str, object], reshuffle: bool) -> Dict[str, object]:
    options = [
        {
            "text": option["text"],
            "is_correct": bool(option["is_correct"]),
        }
        for option in question["options"]
    ]
    if reshuffle:
        random.shuffle(options)

    return {
        "question": question["question"],
        "correct": question["correct"],
        "competency": question["competency"],
        "source_file": question["source_file"],
        "options": options,
    }


def init_state() -> None:
    defaults = {
        "quiz_started": False,
        "questions": [],
        "current_index": 0,
        "score": 0,
        "checked": False,
        "last_correct": False,
        "wrong_log": [],
        "attempt_history": [],
        "attempt_saved": False,
        "quiz_meta": {},
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reset_quiz_state(preserve_history: bool = True) -> None:
    history = st.session_state.get("attempt_history", []) if preserve_history else []

    st.session_state["quiz_started"] = False
    st.session_state["questions"] = []
    st.session_state["current_index"] = 0
    st.session_state["score"] = 0
    st.session_state["checked"] = False
    st.session_state["last_correct"] = False
    st.session_state["wrong_log"] = []
    st.session_state["attempt_saved"] = False
    st.session_state["quiz_meta"] = {}
    st.session_state["attempt_history"] = history

    for key in list(st.session_state.keys()):
        if str(key).startswith("choice_"):
            del st.session_state[key]


def set_quiz_session(
    questions: List[Dict[str, object]],
    competency_label: str,
    mode_label: str,
) -> None:
    reset_quiz_state(preserve_history=True)

    source_files = sorted(
        {
            str(question.get("source_file", "")).strip()
            for question in questions
            if str(question.get("source_file", "")).strip()
        }
    )

    st.session_state["quiz_started"] = True
    st.session_state["questions"] = questions
    st.session_state["quiz_meta"] = {
        "competency": competency_label,
        "mode": mode_label,
        "source_files": source_files,
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def start_quiz(pool: pd.DataFrame, count: int, competency_label: str) -> None:
    questions = build_questions(pool, count)
    if not questions:
        st.error("Не удалось собрать вопросы. Проверьте исходные данные.")
        return

    set_quiz_session(
        questions=questions,
        competency_label=competency_label,
        mode_label="Основная викторина",
    )


def start_mistake_quiz() -> None:
    wrong_log = st.session_state.get("wrong_log", [])
    if not wrong_log:
        st.warning("Нет ошибок для тренировки.")
        return

    retrain_questions: List[Dict[str, object]] = []
    for item in wrong_log:
        question_data = item.get("question_data")
        if question_data:
            retrain_questions.append(clone_question(question_data, reshuffle=True))

    if not retrain_questions:
        st.warning("Не удалось подготовить тренировку ошибок.")
        return

    random.shuffle(retrain_questions)

    competency = st.session_state.get("quiz_meta", {}).get(
        "competency", "Все файлы"
    )

    set_quiz_session(
        questions=retrain_questions,
        competency_label=competency,
        mode_label="Тренировка ошибок",
    )


def register_attempt(total: int) -> None:
    if st.session_state.get("attempt_saved"):
        return

    score = st.session_state.get("score", 0)
    percentage = (score / total * 100.0) if total else 0.0
    meta = st.session_state.get("quiz_meta", {})

    record = {
        "Дата и время": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Режим": meta.get("mode", "Основная викторина"),
        "Выборка": meta.get("competency", "Все файлы"),
        "Вопросов": total,
        "Верно": score,
        "Ошибок": max(total - score, 0),
        "Процент": round(percentage, 1),
        "Файлы": ", ".join(
            display_file_name(file_name) for file_name in meta.get("source_files", [])
        ),
    }

    st.session_state["attempt_history"].append(record)
    st.session_state["attempt_saved"] = True


def dataframe_to_excel_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="Статистика")
    return buffer.getvalue()


def render_attempt_history() -> None:
    history = st.session_state.get("attempt_history", [])
    if not history:
        return

    st.subheader("Статистика попыток")
    frame = pd.DataFrame(history)
    st.dataframe(frame, use_container_width=True, hide_index=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_bytes = frame.to_csv(index=False).encode("utf-8-sig")
    excel_bytes = dataframe_to_excel_bytes(frame)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "Скачать CSV",
            data=csv_bytes,
            file_name=f"quiz_stats_{timestamp}.csv",
            mime="text/csv",
            key="download_stats_csv",
        )
    with col2:
        st.download_button(
            "Скачать Excel",
            data=excel_bytes,
            file_name=f"quiz_stats_{timestamp}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="download_stats_xlsx",
        )
    with col3:
        if st.button("Очистить статистику", key="clear_stats"):
            st.session_state["attempt_history"] = []
            st.rerun()


def render_results(total: int) -> None:
    register_attempt(total)

    score = st.session_state["score"]
    percentage = (score / total * 100.0) if total else 0.0
    meta = st.session_state.get("quiz_meta", {})

    st.subheader("Результат")
    st.metric("Счёт", f"{score}/{total}", f"{percentage:.1f}%")
    st.caption(
        f"Режим: {meta.get('mode', 'Основная викторина')} | "
        f"Выборка: {meta.get('competency', 'Все файлы')}"
    )

    if percentage >= 90:
        st.success("Отличный результат.")
    elif percentage >= 70:
        st.info("Хороший результат.")
    elif percentage >= 50:
        st.warning("Неплохо, но есть куда расти.")
    else:
        st.warning("Нужно ещё потренироваться.")

    if st.session_state["wrong_log"]:
        with st.expander(f"Разбор ошибок ({len(st.session_state['wrong_log'])})"):
            for idx, item in enumerate(st.session_state["wrong_log"], start=1):
                st.markdown(f"**{idx}. {item['question']}**")
                st.write(f"Ваш ответ: {item['selected']}")
                st.write(f"Правильный ответ: {item['correct']}")
                st.caption(f"Файл: {display_file_name(item['source_file'])}")
                st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Новая викторина"):
            reset_quiz_state(preserve_history=True)
            st.rerun()
    with col2:
        if st.session_state["wrong_log"] and st.button("Тренировать ошибки"):
            start_mistake_quiz()
            st.rerun()


def render_quiz() -> None:
    questions = st.session_state["questions"]
    total = len(questions)
    index = st.session_state["current_index"]

    if index >= total:
        render_results(total)
        return

    question = questions[index]
    progress = index / total if total else 0.0

    st.progress(progress)
    st.caption(f"Вопрос {index + 1} из {total}")
    st.subheader(question["question"])
    st.caption(f"Файл: {display_file_name(question['source_file'])}")

    option_indexes = list(range(len(question["options"])))
    choice_key = f"choice_{index}"

    st.radio(
        "Выберите один вариант:",
        option_indexes,
        format_func=lambda i: question["options"][i]["text"],
        key=choice_key,
        disabled=st.session_state["checked"],
    )

    if not st.session_state["checked"]:
        if st.button("Проверить ответ", type="primary"):
            selected_index = st.session_state.get(choice_key)
            selected = question["options"][selected_index]
            is_correct = bool(selected["is_correct"])

            st.session_state["checked"] = True
            st.session_state["last_correct"] = is_correct

            if is_correct:
                st.session_state["score"] += 1
            else:
                st.session_state["wrong_log"].append(
                    {
                        "question": question["question"],
                        "selected": selected["text"],
                        "correct": question["correct"],
                        "competency": question["competency"],
                        "source_file": question["source_file"],
                        "question_data": clone_question(question, reshuffle=False),
                    }
                )

            st.rerun()
    else:
        if st.session_state["last_correct"]:
            st.success("Верно.")
        else:
            st.error(f"Неверно. Правильный ответ: {question['correct']}")

        label = "Завершить" if index + 1 == total else "Следующий вопрос"
        if st.button(label):
            st.session_state["current_index"] = index + 1
            st.session_state["checked"] = False
            st.session_state["last_correct"] = False
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="Тренажёр викторин", page_icon="✅", layout="wide")
    init_state()

    st.title("Тренажёр викторин из Excel")
    st.write(
        "Загрузите один или несколько Excel-файлов, выберите компетенцию и тренируйтесь. "
        "Колонка с типом ответа (например, множественный выбор), если есть, автоматически игнорируется."
    )

    uploaded_files = st.file_uploader(
        "Загрузите Excel-файлы",
        type=["xlsx", "xls"],
        accept_multiple_files=True,
    )

    if not uploaded_files:
        st.info("Загрузите хотя бы один файл, чтобы начать.")
        render_attempt_history()
        return

    data, errors, warnings = parse_uploaded_files(uploaded_files)

    for message in errors:
        st.error(message)

    for message in warnings:
        st.warning(message)

    if data.empty:
        render_attempt_history()
        st.stop()

    st.caption(f"Загружено валидных вопросов: {len(data)}")

    all_files = "Все файлы"
    files = sorted(data["source_file"].dropna().astype(str).unique().tolist())
    selected_file = st.selectbox(
        "Выберите файл (как компетенцию)",
        [all_files] + files,
        format_func=lambda value: (
            value if value == all_files else display_file_name(value)
        ),
    )

    if selected_file == all_files:
        pool = data
    else:
        pool = data[data["source_file"] == selected_file]

    if pool.empty:
        st.warning("Для выбранного файла вопросов нет.")
        render_attempt_history()
        return

    st.caption(f"В выбранной выборке: {len(pool)} вопросов")

    default_count = min(20, len(pool))
    quiz_count = st.number_input(
        "Количество вопросов в викторине",
        min_value=1,
        max_value=len(pool),
        value=default_count,
        step=1,
    )

    if st.button("Начать викторину", type="primary"):
        selection_label = (
            all_files if selected_file == all_files else display_file_name(selected_file)
        )
        start_quiz(pool, int(quiz_count), selection_label)
        st.rerun()

    if st.session_state["quiz_started"]:
        st.divider()
        render_quiz()

    st.divider()
    render_attempt_history()


if __name__ == "__main__":
    main()
