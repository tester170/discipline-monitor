"""База лиц на моделях InsightFace (набор buffalo_l, как в первой части), без пакета insightface.

Детектор SCRFD (det_10g.onnx) и распознаватель ArcFace (w600k_r50) запускаются через onnxruntime на процессоре.
Предобработка повторяет код insightface, поэтому эмбеддинги совпадают с FaceAnalysis(), и база лиц
faces_db.pkl из первой части работает без изменений.
"""
import os
import pickle
import threading

import cv2
import numpy as np
import onnxruntime as ort

# Положение пяти точек лица (глаза, нос, уголки рта) на выровненном изображении 112×112 — как в insightface
ARCFACE_POINTS = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                           [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


class SafeUnpickler(pickle.Unpickler):
    """Читает из pickle только массивы NumPy: загруженный пользователем файл не может выполнить код на сервере."""
    ALLOWED = {("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
               ("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
               ("numpy._core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"Недопустимый объект в файле базы: {module}.{name}")
        return super().find_class(module, name)


DET_SIZE = 640           # размер входа детектора лиц (как det_size в insightface)
DET_THRESHOLD = 0.5      # уверенность детектора лиц


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2                            # число потоков процессора
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def similarity_transform(src, dst):
    """Поворот, масштаб и сдвиг, переводящие точки src в dst (метод Умеямы, как в insightface)."""
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(cov) < 0:
        d[1] = -1
    rotation = u @ np.diag(d) @ vt
    scale = (s * d).sum() / src_c.var(0).sum()
    shift = dst_mean - scale * rotation @ src_mean
    return np.hstack([scale * rotation, shift[:, None]])        # матрица 2×3 для cv2.warpAffine


class FaceBase:
    def __init__(self, detector_path, recognizer_path, db_path):
        self.detector = session(detector_path)                  # детектор лиц SCRFD
        self.recognizer = session(recognizer_path)              # распознаватель ArcFace
        self.lock = threading.Lock()                            # база меняется из интерфейса и из потока камеры
        self.db_path = db_path
        self.db = self.load(open(db_path, "rb")) if os.path.exists(db_path) else {}

    @staticmethod
    def load(file):
        """База лиц из открытого файла: имя -> {"embeddings": [...], "photo": изображение или None}.
        Понимает и формат первой части: имя -> эмбеддинг."""
        data = SafeUnpickler(file).load()
        return {name: item if isinstance(item, dict) else {"embeddings": [np.asarray(item)], "photo": None}
                for name, item in data.items()}

    def find(self, image):
        """Лица на изображении: список (рамка x1, y1, x2, y2, 5 точек лица 5×2, уверенность)."""
        h, w = image.shape[:2]
        scale = DET_SIZE / max(h, w)                            # уменьшаем, сохраняя пропорции
        nh, nw = int(h * scale), int(w * scale)
        canvas = np.zeros((DET_SIZE, DET_SIZE, 3), np.uint8)    # кадр в левом верхнем углу чёрного квадрата
        canvas[:nh, :nw] = cv2.resize(image, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (DET_SIZE, DET_SIZE), (127.5, 127.5, 127.5), swapRB=True)
        outputs = self.detector.run(None, {self.detector.get_inputs()[0].name: blob})
        boxes, points, scores = [], [], []
        for i, stride in enumerate([8, 16, 32]):                # три масштаба сетки детектора
            score = outputs[i].ravel()
            side = DET_SIZE // stride
            centers = np.stack(np.mgrid[:side, :side][::-1], axis=-1).reshape(-1, 2) * stride
            centers = np.repeat(centers, 2, axis=0).astype(np.float32)   # по 2 якоря в каждой точке сетки
            keep = score >= DET_THRESHOLD
            d = outputs[i + 3][keep] * stride                   # расстояния до сторон рамки
            c = centers[keep]
            boxes.append(np.stack([c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], 1))
            k = outputs[i + 6][keep] * stride                   # смещения пяти точек лица
            points.append((c[:, None, :] + k.reshape(-1, 5, 2)))
            scores.append(score[keep])
        boxes = np.concatenate(boxes) / scale                   # обратно в координаты кадра
        points = np.concatenate(points) / scale
        scores = np.concatenate(scores)
        order = cv2.dnn.NMSBoxes([[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes.tolist()],
                                 scores.tolist(), DET_THRESHOLD, 0.4)   # убираем повторные рамки
        return [(boxes[j], points[j], float(scores[j])) for j in np.array(order).ravel()]

    def embedding(self, image, face):
        """Эмбеддинг лица ArcFace (512 чисел), как face.embedding в insightface."""
        matrix = similarity_transform(face[1], ARCFACE_POINTS)  # выравнивание по пяти точкам
        aligned = cv2.warpAffine(image, matrix, (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(aligned, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        return self.recognizer.run(None, {self.recognizer.get_inputs()[0].name: blob})[0][0]

    def register(self, name, images):
        """Регистрирует человека по одному или нескольким изображениям; на каждом должно быть ровно одно лицо."""
        embeddings, photo, skipped = [], None, 0
        for image in images:
            faces = self.find(image)
            if len(faces) != 1:                                 # нет лица или лиц несколько
                skipped += 1
                continue
            embeddings.append(self.embedding(image, faces[0]))
            if photo is None:                                   # фото для списка — первое найденное лицо
                x1, y1, x2, y2 = faces[0][0].astype(int)
                photo = image[max(0, y1):y2, max(0, x1):x2]
        if embeddings:
            with self.lock:
                person = self.db.setdefault(name, {"embeddings": [], "photo": None})
                person["embeddings"] += embeddings
                if person["photo"] is None:                     # у базы первой части фото нет
                    person["photo"] = photo
                self.save()
        return len(embeddings), skipped

    def merge(self, file):
        """Добавляет базу из открытого файла (например, faces_db.pkl первой части)."""
        with self.lock:
            for name, item in self.load(file).items():
                person = self.db.setdefault(name, {"embeddings": [], "photo": item["photo"]})
                person["embeddings"] += item["embeddings"]
            self.save()
        return len(self.db)

    def remove(self, name):
        with self.lock:
            self.db.pop(name, None)
            self.save()

    def save(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        pickle.dump(self.db, open(self.db_path, "wb"))

    def recognize(self, embedding, threshold):
        """(имя, сходство) самого похожего человека; «Неизвестный», если сходство ниже порога или база пуста."""
        with self.lock:
            people = list(self.db.items())
        if not people:
            return "Неизвестный", None
        e = embedding / np.linalg.norm(embedding)
        scores = {}
        for name, person in people:
            mean = np.mean([v / np.linalg.norm(v) for v in person["embeddings"]], axis=0)   # среднее по фотографиям
            scores[name] = float(e @ mean / np.linalg.norm(mean))   # косинусное сходство
        best = max(scores, key=scores.get)
        return (best if scores[best] >= threshold else "Неизвестный"), scores[best]

    def violator(self, candidates, threshold):
        """Нарушитель по кадрам нарушения.

        На каждом кадре берётся лицо, ближайшее к предмету нарушения (не дальше трёх ширин лица):
        лицо соседа может быть крупнее, но дальше. Из этих лиц по всем кадрам выбирается самое крупное —
        оно распознаётся лучше.
        candidates — список (кадр, рамки предмета нарушения на этом кадре).
        Возвращает (имя, сходство, изображение лица) или ("Неизвестный", None, None).
        """
        best = None
        for frame, boxes in candidates:
            nearest = None                                                     # (расстояние в ширинах лица, ширина, лицо)
            for face in self.find(frame):
                x1, y1, x2, y2 = face[0]
                w = x2 - x1
                fx, fy = (x1 + x2) / 2, (y1 + y2) / 2                          # центр лица
                dist = min(np.hypot(fx - (b[0] + b[2]) / 2, fy - (b[1] + b[3]) / 2) for b in boxes) / w
                if dist <= 3 and (nearest is None or dist < nearest[0]):       # ближайшее лицо рядом с предметом
                    nearest = (dist, w, face)
            if nearest and (best is None or nearest[1] > best[0]):             # самое крупное из ближайших
                best = (nearest[1], frame, nearest[2])
        if best is None:
            return "Неизвестный", None, None
        _, frame, face = best
        name, score = self.recognize(self.embedding(frame, face), threshold)
        x1, y1, x2, y2 = face[0].astype(int)
        return name, score, frame[max(0, y1):y2, max(0, x1):x2].copy()
