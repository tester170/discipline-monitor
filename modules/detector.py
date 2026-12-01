"""Детектор объектов YOLO26 в формате ONNX: работает на процессоре через onnxruntime, без PyTorch."""
import ast

import cv2
import numpy as np
import onnxruntime as ort


class Detector:
    def __init__(self, path, threads=2):
        options = ort.SessionOptions()                       # настройки onnxruntime
        options.intra_op_num_threads = threads               # число потоков процессора
        self.session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map   # метаданные, записанные Ultralytics при экспорте
        self.names = ast.literal_eval(meta["names"])         # номер класса -> название
        self.size = ast.literal_eval(meta["imgsz"])[0]       # размер входа сети (640)
        self.input = self.session.get_inputs()[0].name       # имя входа сети

    def __call__(self, frame, conf):
        """Объекты на кадре: список (название класса, уверенность, (x1, y1, x2, y2))."""
        h, w = frame.shape[:2]                               # размер кадра
        scale = self.size / max(h, w)                        # масштаб, чтобы кадр поместился во вход сети
        nh, nw = round(h * scale), round(w * scale)          # размер уменьшенного кадра
        top, left = (self.size - nh) // 2, (self.size - nw) // 2   # поля сверху и слева
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)  # серый квадрат входа сети
        canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255   # BGR -> RGB, HWC -> NCHW, 0..1
        output = self.session.run(None, {self.input: blob})[0][0]   # 300 строк: x1, y1, x2, y2, уверенность, класс
        objects = []
        for x1, y1, x2, y2, score, cls in output:
            if score < conf:                                 # ниже порога уверенности
                continue
            box = ((x1 - left) / scale, (y1 - top) / scale,  # координаты обратно в кадр
                   (x2 - left) / scale, (y2 - top) / scale)
            objects.append((self.names[int(cls)], float(score), box))
        return objects
