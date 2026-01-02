import os
import json
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from datetime import datetime
import webbrowser
import threading

app = Flask(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "skin_cnn_model.h5")
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
DATA_FOLDER = os.path.join(BASE_DIR, 'data')
PROGRESS_FILE = os.path.join(DATA_FOLDER, 'progress.json')

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)

# Load CNN Model
if os.path.exists(MODEL_PATH):
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
else:
    raise FileNotFoundError(f"❌ Model not found at: {MODEL_PATH}")

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# 🌸 Corrected Skin Info (based on your dataset folders)
skin_data = {
    "acne": {
        "goals": "Reduce breakouts and prevent acne recurrence.",
        "routine": [
            "Use salicylic acid or benzoyl peroxide face wash.",
            "Avoid touching your face frequently.",
            "Use oil-free, non-comedogenic moisturizers."
        ],
        "tips": ["Cleanse twice daily and eat low-sugar foods."]
    },
    "dryness": {
        "goals": "Rehydrate and repair the skin barrier.",
        "routine": [
            "Use a creamy, gentle cleanser.",
            "Apply moisturizer immediately after washing.",
            "Avoid hot showers and harsh scrubs."
        ],
        "tips": ["Drink water regularly and use a humidifier."]
    },
    "normal": {
        "goals": "Maintain natural glow and balance.",
        "routine": [
            "Use a mild cleanser and light moisturizer.",
            "Exfoliate once or twice weekly.",
            "Apply sunscreen daily."
        ],
        "tips": ["Stick to a simple and consistent skincare routine."]
    },
    "oily": {
        "goals": "Control excess oil and prevent acne.",
        "routine": [
            "Use an oil-free cleanser.",
            "Apply a lightweight gel moisturizer.",
            "Use blotting papers during the day."
        ],
        "tips": ["Avoid over-washing; it increases oil production."]
    },
    "redness": {
        "goals": "Calm irritation and reduce inflammation.",
        "routine": [
            "Use fragrance-free, soothing products.",
            "Avoid alcohol-based toners.",
            "Use aloe vera or green tea-based creams."
        ],
        "tips": ["Avoid spicy food and excessive sun exposure."]
    }
}


# ---------------- ROUTES ----------------

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return redirect(url_for('home'))

    file = request.files['file']
    if file.filename == '':
        return redirect(url_for('home'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)

        # Preprocess
        img = tf.keras.preprocessing.image.load_img(file_path, target_size=(128, 128))
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        # Predict
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)[0]
        classes = ['acne', 'dryness', 'normal', 'oily', 'redness']

        skin_type = classes[predicted_class]
        confidence = round(np.max(predictions) * 100, 2)

        skin_info = skin_data.get(skin_type, {
            "goals": "No data available.",
            "routine": [],
            "tips": ["Try re-uploading a clearer image."]
        })

        return render_template(
            'result.html',
            skin_type=skin_type.capitalize(),
            confidence=confidence,
            image=f"uploads/{filename}",
            goals=skin_info["goals"],
            routine=skin_info["routine"],
            tips=skin_info["tips"]
        )

    return redirect(url_for('home'))


@app.route('/progress', methods=['GET', 'POST'])
def progress():
    if request.method == 'POST':
        file = request.files.get('image')
        note = request.form.get('notes', '')
        hydration = request.form.get('hydration', '')

        if file and allowed_file(file.filename):
            filename = secure_filename(f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{file.filename}")
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(file_path)

            feedback = analyze_progress(note, hydration)

            entry = {
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "image": f"uploads/{filename}",
                "notes": note,
                "hydration": hydration,
                "feedback": feedback
            }

            data = []
            if os.path.exists(PROGRESS_FILE):
                try:
                    with open(PROGRESS_FILE, 'r') as f:
                        data = json.load(f)
                except json.JSONDecodeError:
                    data = []

            data.append(entry)
            with open(PROGRESS_FILE, 'w') as f:
                json.dump(data, f, indent=4)

        return redirect(url_for('progress'))

    progress_data = []
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, 'r') as f:
                progress_data = json.load(f)
        except json.JSONDecodeError:
            progress_data = []

    return render_template('progress.html', progress_data=progress_data)


def analyze_progress(note, hydration):
    note_lower = note.lower()
    feedback = []
    if "dry" in note_lower:
        feedback.append("Skin seems dry — use more moisturizer and hydrate well.")
    if "oily" in note_lower:
        feedback.append("Skin looks oily — try lightweight moisturizers and clay masks.")
    if "pimple" in note_lower or "acne" in note_lower:
        feedback.append("Pimples visible — avoid touching your face and use salicylic acid.")
    if "bright" in note_lower or "glow" in note_lower:
        feedback.append("Glow improving — keep up your current routine!")
    if "red" in note_lower or "irritation" in note_lower:
        feedback.append("Redness detected — use soothing products like aloe or cica.")
    if hydration.lower() == "low":
        feedback.append("Increase water intake for better hydration.")
    elif hydration.lower() == "high":
        feedback.append("Hydration level looks great — keep it up!")

    if not feedback:
        feedback.append("Skin condition seems stable — continue your routine.")
    return " ".join(feedback)


def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000/")


if __name__ == "__main__":
    threading.Timer(1.0, open_browser).start()
    app.run(debug=True)
