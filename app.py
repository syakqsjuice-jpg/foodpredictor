# app.py
import os, io, time, requests, base64
from flask import Flask, request, jsonify
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = os.environ.get('MODEL_PATH', '/app/model.h5')
LABELS_PATH = os.environ.get('LABELS_PATH', '/app/labels.txt')
FIREBASE_DB_URL = os.environ.get('https://smartpantry-41e95-default-rtdb.asia-southeast1.firebasedatabase.app')  # e.g. https://your-db...firebaseio.com
PREDICT_SECRET = os.environ.get('wogKumx4EOkpYtQLH7RyA7PGd2bHbx0ZjFCRMQXF','')

# load model + labels (on startup)
model = load_model(MODEL_PATH)
with open(LABELS_PATH,'r') as f:
    labels = [l.strip() for l in f if l.strip()]

# simple mapping: food -> {freshness: days_left}
days_map = {
  'banana': {'fresh': 6, 'nearspoiled': 2, 'spoiled': 0},
  'apple':  {'fresh': 14, 'nearspoiled': 4, 'spoiled': 0},
  'milk':   {'fresh': 5, 'nearspoiled': 1, 'spoiled': 0},
  'bread':  {'fresh': 3, 'nearspoiled': 1, 'spoiled': 0},
  'eggs':   {'fresh': 20, 'nearspoiled': 5, 'spoiled': 0}
}

def predict_from_bytes(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    img = img.resize((224,224))    # change if your model expects different size
    arr = np.array(img)/255.0
    arr = np.expand_dims(arr, 0)
    preds = model.predict(arr)[0]
    idx = int(np.argmax(preds))
    label = labels[idx]
    confidence = float(preds[idx])
    return label, confidence

def write_to_firebase(obj):
    if not FIREBASE_DB_URL:
        return False
    url = FIREBASE_DB_URL.rstrip('/') + '/inventory/last_item.json'
    r = requests.put(url, json=obj, timeout=10)
    return r.status_code in (200,201)

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    # simple secret (optional)
    if PREDICT_SECRET:
        key = request.args.get('key') or request.headers.get('X-API-KEY')
        if key != PREDICT_SECRET:
            return jsonify({'error':'forbidden'}),403

    # Accept raw image body, multipart 'file', or JSON base64
    img_bytes = None
    if request.content_type and 'image' in request.content_type:
        img_bytes = request.data
    elif 'file' in request.files:
        img_bytes = request.files['file'].read()
    elif request.json and request.json.get('image_base64'):
        img_bytes = base64.b64decode(request.json['image_base64'])
    else:
        return jsonify({'error':'no image provided'}), 400

    try:
        label, conf = predict_from_bytes(img_bytes)
    except Exception as e:
        return jsonify({'error':'predict_failed', 'detail': str(e)}), 500

    # parse label like "banana_fresh"
    if '_' in label:
        food, freshness = label.split('_',1)
    else:
        food, freshness = label, 'unknown'
    days_left = days_map.get(food, {}).get(freshness, None)

    payload = {
      'food': food,
      'freshness': freshness,
      'days_until_spoiled': days_left,
      'confidence': conf,
      'updatedAt': int(time.time())
    }

    ok = write_to_firebase(payload)
    return jsonify({'result': payload, 'firebase_write': ok})
