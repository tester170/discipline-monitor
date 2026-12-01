"""Система мониторинга дисциплины на занятиях: веб-интерфейс Streamlit.

Запуск: streamlit run app.py
"""
import os
import tempfile
import time
import uuid
from datetime import datetime, timedelta

import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from modules.detector import Detector
from modules.faces import FaceBase
from modules.report import build_report
from modules.tracker import ViolationTracker

# ═══════════════════════════ НАСТРОЙКИ ПРИЛОЖЕНИЯ ═══════════════════════════
ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(ROOT, "models", "yolo26n.onnx")                     # детектор (замените на свою модель)
FACE_DETECTOR = os.path.join(ROOT, "models", "det_10g.onnx")              # детектор лиц InsightFace (buffalo_l)
FACE_RECOGNIZER = os.path.join(ROOT, "models", "w600k_r50_fp16.onnx")    # распознаватель InsightFace (buffalo_l)
DATABASE = os.path.join(ROOT, "database", "faces_db.pkl")                # база лиц
VIOLATIONS = {                                                           # нарушение -> классы детектора
    "Телефон": ["cell phone", "phone_usage"],
    "Сон": ["sleeping"],
    "Еда и напитки": ["bottle", "cup", "wine glass", "banana", "apple", "sandwich", "orange",
                      "hot dog", "pizza", "donut", "cake", "food"],
}
STUN = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}     # сервер STUN для WebRTC

st.set_page_config(page_title="Мониторинг дисциплины", page_icon="🎓", layout="wide",
                   initial_sidebar_state="expanded")


@st.cache_resource
def load_detector():
    return Detector(MODEL)                                              # модель загружается один раз на сервер


@st.cache_resource
def load_faces():
    return FaceBase(FACE_DETECTOR, FACE_RECOGNIZER, DATABASE)


detector = load_detector()
faces = load_faces()
if "session" not in st.session_state:                                   # своя папка результатов у каждого пользователя
    st.session_state.session = uuid.uuid4().hex[:8]
OUT = os.path.join(ROOT, "outputs", st.session_state.session)

# ═══════════════════════════ БОКОВАЯ ПАНЕЛЬ ═══════════════════════════
st.sidebar.header("Настройки")
source = st.sidebar.radio("Источник видео", ["Видеофайл", "URL", "Веб-камера"])
conf = st.sidebar.slider("Порог уверенности", 0.1, 1.0, 0.35, 0.05)
buffer = st.sidebar.slider("Буфер записи, с", 1, 30, 3,
                           help="Нарушение заканчивается, если предмета нет дольше этого времени; "
                                "столько же секунд видео записывается после нарушения")
stride = st.sidebar.slider("Пропуск кадров", 1, 5, 2, help="Анализировать каждый N-й кадр")
min_time = st.sidebar.slider("Минимальная длительность нарушения, с", 0.0, 5.0, 1.5, 0.5,
                             help="Более короткое появление предмета не считается нарушением")
threshold = st.sidebar.slider("Порог сходства лиц", 0.2, 0.8, 0.5, 0.05,
                              help="Ниже порога нарушитель записывается как «Неизвестный»")
st.sidebar.subheader("Типы нарушений")
model_classes = set(detector.names.values())
watched = {}                                                            # класс детектора -> нарушение
for kind, classes in VIOLATIONS.items():
    present = [c for c in classes if c in model_classes]               # классы, которые знает модель
    checked = st.sidebar.checkbox(kind, value=bool(present), disabled=not present,
                                  help=None if present else "В модели нет класса для этого нарушения")
    if checked:
        watched.update({c: kind for c in present})
if st.sidebar.button("Очистить журнал", width="stretch"):
    st.session_state.pop("tracker", None)
    st.session_state.pop("cam_state", None)

settings = {"порог уверенности": conf, "буфер записи, с": buffer, "пропуск кадров": stride,
            "минимальная длительность, с": min_time, "порог сходства лиц": threshold}


def new_tracker(fps, clock):
    """Новый журнал и запись нарушений с текущими настройками."""
    tracker = ViolationTracker(OUT, faces, fps, min_time, buffer, threshold, clock)
    st.session_state.tracker = tracker
    return tracker


def analyse(frame):
    """Детекция на кадре: нарушения (нарушение -> рамки) и кадр с рамками."""
    found, view = {}, frame.copy()
    for name, score, (x1, y1, x2, y2) in detector(frame, conf):
        if name not in watched:                                         # класс не означает нарушение
            continue
        found.setdefault(watched[name], []).append((x1, y1, x2, y2))
        cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
        cv2.putText(view, f"{name} {score:.2f}", (int(x1), max(20, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return found, view


# Если прошлый запуск прервали кнопкой «Остановить», закрываем незаконченные нарушения
if st.session_state.get("running"):
    st.session_state.tracker.finish_all()
    st.session_state.running = False

st.title("🎓 Мониторинг дисциплины на занятиях")
tab_monitor, tab_faces = st.tabs(["Мониторинг", "База лиц"])

# ═══════════════════════════ ЖУРНАЛ И СТАТИСТИКА ═══════════════════════════
with tab_monitor:
    col_video, col_log = st.columns([3, 2])
    with col_log:
        st.subheader("Журнал нарушений")
        log_box = st.empty()                                            # журнал и статистика


def render_log(tracker):
    """Таблица журнала и статистика в текущем контейнере."""
    journal = tracker.table() if tracker else []
    if not journal:
        st.info("Нарушений пока нет")
        return
    table = pd.DataFrame(journal)
    table["Видео"] = table["Видео"].map(os.path.basename)                 # имя файла фрагмента
    table = table[["№", "Начало", "Нарушение", "Длительность, с", "Нарушитель", "Сходство", "Видео", "Статус"]]
    st.dataframe(table, hide_index=True, width="stretch")
    a, b, c = st.columns(3)
    a.metric("Нарушений", len(journal))
    b.metric("Нарушитель определён", sum(e["Нарушитель"] not in ("Неизвестный", "определяется…") for e in journal))
    c.metric("Идёт сейчас", sum(e["Статус"] == "идёт" for e in journal))
    st.bar_chart(pd.Series([e["Нарушение"] for e in journal]).value_counts(), horizontal=True)


def show_log(tracker):
    """Обновляет журнал в его области (во время обработки видео)."""
    with log_box.container():
        render_log(tracker)


def process_capture(cap, fps, clock, live):
    """Покадровая обработка видеофайла или потока по URL с выводом в интерфейс."""
    tracker = new_tracker(fps, clock)
    st.session_state.running = True
    frame_box = col_video.empty()                                       # область просмотра видео
    status = col_video.empty()
    i, start, failures = 0, time.time(), 0
    while True:
        ret, frame = cap.read()
        if not ret:
            if live and failures < 3:                                   # обрыв потока: переподключение
                failures += 1
                status.warning(f"Поток прервался, переподключение ({failures} из 3)…")
                cap.release()
                time.sleep(2)
                cap = open_url(st.session_state.url)
                continue
            break
        failures = 0
        t = time.time() - start if live else i / fps                    # время от начала наблюдения
        found = None
        if i % stride == 0:
            found, view = analyse(frame)
            frame_box.image(view, channels="BGR", output_format="JPEG", width="stretch")
        tracker.update(frame, t, found)
        if i % (stride * 10) == 0:
            show_log(tracker)
            status.caption(f"Время: {clock(t)}")
        i += 1
    cap.release()
    tracker.finish_all()
    st.session_state.running = False
    show_log(tracker)
    if i == 0:
        status.error("Не удалось получить ни одного кадра. Проверьте адрес и формат видео.")
    else:
        status.success(f"Обработка завершена, кадров: {i}")


def open_url(url):
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000,
                                                 cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000])
    return cap


# ═══════════════════════════ ИСТОЧНИКИ ВИДЕО ═══════════════════════════
with tab_monitor, col_video:
    st.subheader("Видео")
    if not watched:
        st.warning("Выберите хотя бы один тип нарушения на боковой панели")

    if source == "Видеофайл":
        upload = st.file_uploader("Видеофайл", type=["mp4", "avi", "mov", "mkv"])
        if upload and st.button("Запустить", type="primary") and watched:
            path = os.path.join(tempfile.gettempdir(), f"{st.session_state.session}_{upload.name}")
            with open(path, "wb") as f:
                f.write(upload.getbuffer())                             # сохраняем загруженный файл
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            st.button("Остановить")
            process_capture(cap, fps, lambda t: f"{int(t // 60):02d}:{t % 60:04.1f}", live=False)
            os.remove(path)                                             # загруженный файл больше не нужен

    elif source == "URL":
        url = st.text_input("Адрес видеопотока или видеофайла", placeholder="rtsp://… или http://…/stream.m3u8")
        if st.button("Подключиться", type="primary") and watched:
            if not url.startswith(("rtsp://", "rtmp://", "http://", "https://")):
                st.error("Адрес должен начинаться с rtsp://, rtmp://, http:// или https://")
            else:
                st.session_state.url = url
                cap = open_url(url)
                if not cap.isOpened():
                    st.error("Не удалось подключиться к видеопотоку. Проверьте адрес и доступность потока.")
                else:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    fps = fps if 0 < fps <= 60 else 25
                    st.button("Остановить")
                    if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:              # у видеофайла известно число кадров
                        process_capture(cap, fps, lambda t: f"{int(t // 60):02d}:{t % 60:04.1f}", live=False)
                    else:                                                  # трансляция: время по часам
                        began = datetime.now()
                        process_capture(cap, fps, lambda t: f"{began + timedelta(seconds=t):%H:%M:%S}", live=True)

    else:  # Веб-камера
        if "cam_state" not in st.session_state:                            # своё состояние для потока камеры
            cam = {"i": 0, "t0": None, "last": None, "view": None}
            cam["tracker"] = new_tracker(15, lambda t: f"{cam['began'] + timedelta(seconds=t):%H:%M:%S}")
            st.session_state.cam_state = cam
        cam = st.session_state.cam_state
        tracker = cam["tracker"]
        st.session_state.tracker = tracker
        tracker.min_time, tracker.buffer, tracker.threshold = min_time, buffer, threshold   # настройки на лету

        def callback(frame: av.VideoFrame) -> av.VideoFrame:
            """Обработка кадра с камеры браузера (выполняется в отдельном потоке)."""
            image = frame.to_ndarray(format="bgr24")
            now = time.time()
            if cam["t0"] is None:                                       # первый кадр: начало отсчёта времени
                cam["t0"], cam["began"] = now, datetime.now()
            elif 0 < now - cam["last"] < 1:                             # частота кадров камеры для записи фрагментов
                tracker.fps = 0.9 * tracker.fps + 0.1 / (now - cam["last"])
            cam["last"] = now
            cam["i"] += 1
            t = now - cam["t0"]
            found = None
            if cam["i"] % stride == 0:
                found, cam["view"] = analyse(image)
            tracker.update(image, t, found)
            view = cam["view"] if cam["view"] is not None else image
            return av.VideoFrame.from_ndarray(view, format="bgr24")

        ctx = webrtc_streamer(key="webcam", mode=WebRtcMode.SENDRECV, rtc_configuration=STUN,
                              video_frame_callback=callback, async_processing=True,
                              media_stream_constraints={"video": True, "audio": False})
        if not ctx.state.playing:
            tracker.finish_all()                                        # камера остановлена: закрываем нарушения

        @st.fragment(run_every=1.0 if ctx.state.playing else None)
        def live_log():
            render_log(tracker)                                         # журнал обновляется раз в секунду
        with col_log:
            live_log()

if source != "Веб-камера":
    show_log(st.session_state.get("tracker"))

# ═══════════════════════════ ОТЧЁТ И ФАЙЛЫ ═══════════════════════════
with tab_monitor, col_log:
    tracker = st.session_state.get("tracker")
    journal = [e for e in tracker.table() if e["Статус"] == "завершено"] if tracker else []
    if journal:
        st.subheader("Отчёт и файлы")
        st.download_button("Скачать отчёт Word", build_report(journal, source, settings),
                           file_name="report.docx", width="stretch",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        csv = pd.DataFrame(journal).drop(columns=["Лицо"]).to_csv(index=False).encode("utf-8-sig")
        st.download_button("Скачать журнал CSV", csv, file_name="journal.csv", width="stretch")
        entry = st.selectbox("Видеофрагмент нарушения", journal,
                             format_func=lambda e: f"№{e['№']}: {e['Нарушение']}, {e['Начало']}, {e['Нарушитель']}")
        st.download_button("Скачать видеофрагмент", open(entry["Видео"], "rb").read(),
                           file_name=os.path.basename(entry["Видео"]), width="stretch")
        if entry["Лицо"]:
            st.image(entry["Лицо"], caption=f"Нарушитель: {entry['Нарушитель']}", width=120)

# ═══════════════════════════ БАЗА ЛИЦ ═══════════════════════════
with tab_faces:
    st.subheader("Регистрация")
    st.caption("На каждой фотографии должно быть одно лицо. Несколько фотографий одного человека "
               "(анфас и небольшие повороты головы) повышают точность распознавания.")
    name = st.text_input("Имя студента")
    photos = st.file_uploader("Фотографии", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    shot = None
    if st.toggle("Снять веб-камерой"):                                  # камера включается только по запросу
        shot = st.camera_input("Снимок с веб-камеры")
    if st.button("Зарегистрировать", type="primary"):
        images = [cv2.imdecode(np.frombuffer(p.getvalue(), np.uint8), cv2.IMREAD_COLOR) for p in photos or []]
        if shot:
            images.append(cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR))
        if not name.strip() or not images:
            st.error("Укажите имя и добавьте хотя бы одну фотографию")
        else:
            added, skipped = faces.register(name.strip(), images)
            if added:
                st.success(f"{name}: добавлено фотографий — {added}" + (f", пропущено — {skipped}" if skipped else ""))
            else:
                st.error("Ни на одной фотографии не найдено ровно одно лицо")

    st.subheader("База из первой части")
    old_db = st.file_uploader("Файл faces_db.pkl", type=["pkl"])
    if old_db and st.button("Добавить в базу"):
        st.success(f"База добавлена, людей в базе: {faces.merge(old_db)}")

    st.subheader(f"Зарегистрировано: {len(faces.db)}")
    for person, item in list(faces.db.items()):
        a, b, c = st.columns([1, 3, 1])
        if item["photo"] is not None:                                   # у базы первой части фотографий нет
            a.image(item["photo"], channels="BGR", width=80)
        b.write(f"**{person}** — фотографий: {len(item['embeddings'])}")
        if c.button("Удалить", key=f"del_{person}"):
            faces.remove(person)
            st.rerun()
