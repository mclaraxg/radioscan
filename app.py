"""
App Flask - Classificador de Raio-X de Tórax (DenseNet121)
=============================================================
Sobe uma imagem de raio-x, o modelo treinado classifica entre as
patologias (CLASSES carregadas de classes.json) e gera Grad-CAM.

Como rodar:
    pip install -r requirements.txt
    python app.py
Depois acesse http://localhost:5000
"""

import os
import json
import io
import base64

import numpy as np
import cv2
from PIL import Image

import tensorflow as tf
from tensorflow.keras import applications
from flask import Flask, request, render_template, jsonify

# --------------------------------------------------------------------
# Configuração
# --------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "densenet121_chestxray.keras")
CLASSES_PATH = os.path.join(MODEL_DIR, "classes.json")
METRICS_PATH = os.path.join(MODEL_DIR, "metricas.json")

IMG_SIZE = 224
ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

# --------------------------------------------------------------------
# Carregamento do modelo e classes (uma vez, na subida do app)
# --------------------------------------------------------------------
print("Carregando modelo... (pode levar alguns segundos)")
modelo = tf.keras.models.load_model(MODEL_PATH)

with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    classes_data = json.load(f)
CLASSES = classes_data["classes"]
NUM_CLASSES = len(CLASSES)

metricas = None
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metricas = json.load(f)

print(f"Modelo carregado. Classes ({NUM_CLASSES}): {CLASSES}")


# --------------------------------------------------------------------
# Pré-processamento (igual ao notebook de treino)
# --------------------------------------------------------------------
def preprocessar_imagem(pil_img):
    """Recebe PIL.Image (RGB), devolve tensor pronto para o modelo + array RGB 224x224."""
    img_rgb = np.array(pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
    img_in = applications.densenet.preprocess_input(img_rgb.astype(np.float32))
    img_in = np.expand_dims(img_in, axis=0)
    return img_in, img_rgb


# --------------------------------------------------------------------
# Grad-CAM (mesma lógica do notebook)
# --------------------------------------------------------------------
def encontrar_ultima_conv(model):
    base = model.get_layer(index=1)
    for layer in reversed(base.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return base, layer.name
    raise RuntimeError("Não encontrou camada Conv2D na base do modelo")


_BASE_LAYER, _LAST_CONV = encontrar_ultima_conv(modelo)


def grad_cam(model, img_array, class_idx, conv_name):
    base = model.get_layer(index=1)
    grad_model = tf.keras.Model(
        inputs=base.input, outputs=[base.get_layer(conv_name).output, base.output]
    )
    with tf.GradientTape() as tape:
        conv_out, pooled = grad_model(img_array)
        x = pooled
        for layer in model.layers[2:]:
            x = layer(x)
        loss = x[:, class_idx]
    grads = tape.gradient(loss, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    hm = tf.squeeze(conv_out[0] @ weights[..., tf.newaxis]).numpy()
    hm = np.maximum(hm, 0)
    return hm / hm.max() if hm.max() > 0 else hm


def sobrepor(img_rgb, hm, alpha=0.4):
    hm_r = cv2.resize(hm, (img_rgb.shape[1], img_rgb.shape[0]))
    colored = cv2.applyColorMap(np.uint8(255 * hm_r), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return np.uint8(np.clip((1 - alpha) * img_rgb + alpha * colored, 0, 255))


def imagem_para_base64(img_array):
    """Converte array numpy RGB (uint8) em string base64 PNG."""
    pil_img = Image.fromarray(img_array.astype("uint8"))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# --------------------------------------------------------------------
# Rotas
# --------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", classes=CLASSES, metricas=metricas)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"erro": "Nenhum arquivo enviado"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"erro": "Nenhum arquivo selecionado"}), 400

    if not allowed_file(file.filename):
        return jsonify({"erro": "Formato não suportado. Use PNG, JPG, JPEG ou BMP."}), 400

    try:
        pil_img = Image.open(file.stream)
    except Exception:
        return jsonify({"erro": "Não foi possível abrir a imagem."}), 400

    # Pré-processar
    img_in, img_rgb = preprocessar_imagem(pil_img)

    # Predição
    probs = modelo.predict(img_in, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    # Top-3
    top_idx = np.argsort(probs)[::-1][:3]
    top3 = [{"classe": CLASSES[i], "prob": float(probs[i])} for i in top_idx]

    todas = [{"classe": CLASSES[i], "prob": float(probs[i])} for i in range(NUM_CLASSES)]
    todas = sorted(todas, key=lambda d: d["prob"], reverse=True)

    # Grad-CAM da classe predita
    hm = grad_cam(modelo, img_in, pred_idx, _LAST_CONV)
    overlay = sobrepor(img_rgb, hm)

    resultado = {
        "classe_predita": CLASSES[pred_idx],
        "confianca": float(probs[pred_idx]),
        "top3": top3,
        "todas_classes": todas,
        "imagem_original": imagem_para_base64(img_rgb),
        "imagem_gradcam": imagem_para_base64(overlay),
    }
    return jsonify(resultado)


@app.route("/sobre")
def sobre():
    return render_template("sobre.html", metricas=metricas, classes=CLASSES)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
