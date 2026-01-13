from flask import Flask, render_template, request
import numpy as np
from PIL import Image
import tensorflow as tf

app = Flask(__name__)


model_podstawowy = tf.keras.models.load_model("model_podstawowy.keras")
model_aug   = tf.keras.models.load_model("model_z_augmentacja.keras")

class_names = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat","Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def przygotowanie_zdjecia(file):
    img = Image.open(file).convert("L")
    img = img.resize((28, 28))
    x = np.array(img) / 255.0
    x = x.reshape(1, 28, 28, 1)
    return x

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    invert = "invert" in request.form 

    if request.method == "POST":
        file = request.files["image"]
        x = przygotowanie_zdjecia(file)
        if (invert == True):
            x = 1-x
        pred_basic = model_podstawowy.predict(x, verbose=0)[0]
        pred_aug   = model_aug.predict(x, verbose=0)[0]

        result = {
            "basic": (
                class_names[np.argmax(pred_basic)],
                float(np.max(pred_basic))
            ),
            "aug": (
                class_names[np.argmax(pred_aug)],
                float(np.max(pred_aug))
            )
        }

    return render_template("index.html", result=result)

app.run(debug=True)
