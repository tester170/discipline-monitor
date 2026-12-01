"""Отслеживание нарушений в реальном времени: правило начала и окончания, запись видеофрагментов, журнал."""
import collections
import os
import threading

import cv2

PRE_SECONDS = 2          # секунд видео до начала нарушения во фрагменте
MAX_WIDTH = 960          # ширина кадров во фрагментах (меньше памяти и места на диске)
MAX_CANDIDATES = 8       # сколько последних кадров с предметом хранить для поиска лица нарушителя


class ViolationTracker:
    def __init__(self, out_dir, faces, fps, min_time, buffer, threshold, clock):
        self.segments = os.path.join(out_dir, "segments")      # папка видеофрагментов
        self.faces_dir = os.path.join(out_dir, "faces")        # папка изображений лиц нарушителей
        os.makedirs(self.segments, exist_ok=True)
        os.makedirs(self.faces_dir, exist_ok=True)
        self.faces = faces                                      # база лиц (FaceBase)
        self.fps = fps                                          # частота кадров фрагментов
        self.min_time = min_time                                # нарушение короче не учитывается, с
        self.buffer = buffer                                    # нарушение заканчивается, если предмета нет дольше, с
        self.threshold = threshold                              # порог сходства лиц
        self.clock = clock                                      # функция: время t (с) -> подпись времени
        self.pre = collections.deque(maxlen=max(1, int(PRE_SECONDS * fps)))   # последние кадры до нарушения
        self.state = {}                                         # нарушение -> текущее состояние
        self.journal = []                                       # журнал нарушений (список словарей)
        self.lock = threading.Lock()                            # защита журнала при работе из другого потока
        self.workers = []                                       # потоки определения нарушителей
        self.size = None                                        # размер кадров фрагментов (задаётся первым кадром)

    def update(self, frame, t, found):
        """Новый кадр видео. found — словарь «нарушение -> рамки предметов» на проанализированном кадре,
        None — кадр не анализировался."""
        if self.size is None:                                   # все кадры фрагментов одного размера,
            h, w = frame.shape[:2]                              # даже если камера меняет разрешение
            self.size = (min(w, MAX_WIDTH), round(h * min(w, MAX_WIDTH) / w))
        small = cv2.resize(frame, self.size)                    # кадр для записи
        with self.lock:
            if found is not None:
                for kind, boxes in found.items():
                    s = self.state.setdefault(kind, {"first": None, "last": None, "entry": None, "writer": None,
                                                     "candidates": collections.deque(maxlen=MAX_CANDIDATES)})
                    if s["last"] is None or t - s["last"] > self.buffer:   # предмет появился заново
                        s["first"] = t
                    s["last"] = t
                    if s["entry"] is None and t - s["first"] >= self.min_time:   # нарушение началось
                        self._start(kind, s)
                    if s["entry"] is not None:
                        s["candidates"].append((frame, boxes))                  # кадр с предметом для поиска лица
            for kind, s in self.state.items():
                if s["entry"] is None:
                    continue
                s["writer"].write(small)                                        # запись фрагмента
                s["entry"]["Длительность, с"] = round(s["last"] - s["first"], 1)
                if t - s["last"] > self.buffer:                                 # предмета нет дольше buffer: конец
                    self._finish(s)
            self.pre.append(small)

    def _start(self, kind, s):
        number = len(self.journal) + 1
        path = os.path.join(self.segments, f"seg_{number:03d}.mp4")
        s["writer"] = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        for old in self.pre:                                                   # секунды до начала нарушения
            s["writer"].write(old)
        s["candidates"].clear()
        s["entry"] = {"№": number, "Начало": self.clock(s["first"]), "Нарушение": kind,
                      "Длительность, с": 0.0, "Нарушитель": "определяется…", "Сходство": None,
                      "Видео": path, "Лицо": None, "Статус": "идёт"}
        self.journal.append(s["entry"])

    def _finish(self, s):
        s["writer"].release()                                                  # фрагмент записан
        s["entry"]["Статус"] = "определяется нарушитель"
        worker = threading.Thread(target=self._identify, args=(s["entry"], list(s["candidates"])))
        worker.start()                                                         # нарушитель определяется в фоне,
        self.workers.append(worker)                                            # видео при этом не останавливается
        s["candidates"].clear()
        s.update({"entry": None, "writer": None, "first": None, "last": None})

    def _identify(self, entry, candidates):
        name, score, crop = self.faces.violator(candidates, self.threshold)   # нарушитель по кадрам с предметом
        path = None
        if crop is not None and crop.size:
            path = os.path.join(self.faces_dir, f"face_{entry['№']:03d}.jpg")
            cv2.imencode(".jpg", crop)[1].tofile(path)                          # imwrite не пишет пути с кириллицей
        with self.lock:
            entry.update({"Нарушитель": name, "Сходство": None if score is None else round(score, 2),
                          "Лицо": path, "Статус": "завершено"})

    def finish_all(self):
        """Закрыть все идущие нарушения (конец видео или остановка)."""
        with self.lock:
            for s in self.state.values():
                if s["entry"] is not None:
                    self._finish(s)
        for worker in self.workers:                                            # дожидаемся определения нарушителей
            worker.join()
        self.workers.clear()

    def table(self):
        """Копия журнала для показа в интерфейсе."""
        with self.lock:
            return [dict(e) for e in self.journal]
