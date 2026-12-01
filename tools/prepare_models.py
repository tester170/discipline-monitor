"""Подготовка моделей для приложения (выполняется один раз, на своём компьютере или в Colab).

python tools/prepare_models.py [best.pt]

1. Модель нарушений YOLO26 (best.pt) выгружается в ONNX с готовыми рамками на выходе (end2end=True).
   Без аргумента выгружается готовая модель yolo26n.pt с классами COCO.
2. Модели InsightFace (набор buffalo_l, как FaceAnalysis() в первой части) скачиваются с GitHub.
   Веса распознавателя сохраняются в 16 битах (87 МБ вместо 174 МБ, ограничение GitHub — 100 МБ),
   вычисления остаются 32-битными, эмбеддинги практически не меняются.

Нужны пакеты, которых нет в requirements.txt приложения: pip install ultralytics onnx
"""
import os
import shutil
import sys
import urllib.request
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from ultralytics import YOLO

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
os.makedirs(MODELS, exist_ok=True)

# 1. Детектор нарушений
weights = sys.argv[1] if len(sys.argv) > 1 else "yolo26n.pt"
exported = YOLO(weights).export(format="onnx", imgsz=640, end2end=True)
shutil.move(exported, os.path.join(MODELS, os.path.basename(exported)))
print("Детектор:", os.path.basename(exported), "— укажите это имя в константе MODEL в app.py")

# 2. Модели InsightFace
urllib.request.urlretrieve("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
                           "buffalo_l.zip")
with zipfile.ZipFile("buffalo_l.zip") as z:
    for name in ["det_10g.onnx", "w600k_r50.onnx"]:
        open(os.path.join(MODELS, name), "wb").write(z.read(name))
os.remove("buffalo_l.zip")

# 3. Веса распознавателя в 16 битах: веса хранятся в float16, перед вычислением приводятся к float32
model = onnx.load(os.path.join(MODELS, "w600k_r50.onnx"))
graph = model.graph
casts, weights16 = [], []
for w in graph.initializer:
    if w.data_type == TensorProto.FLOAT and np.prod(w.dims) > 16:
        weights16.append(numpy_helper.from_array(numpy_helper.to_array(w).astype(np.float16), w.name + "_fp16"))
        casts.append(helper.make_node("Cast", [w.name + "_fp16"], [w.name], to=TensorProto.FLOAT))
    else:
        weights16.append(w)
del graph.initializer[:]
graph.initializer.extend(weights16)
nodes = list(graph.node)
del graph.node[:]
graph.node.extend(casts + nodes)
onnx.save(model, os.path.join(MODELS, "w600k_r50_fp16.onnx"))
os.remove(os.path.join(MODELS, "w600k_r50.onnx"))
print({f: f"{os.path.getsize(os.path.join(MODELS, f)) / 1e6:.1f} МБ" for f in sorted(os.listdir(MODELS))})
