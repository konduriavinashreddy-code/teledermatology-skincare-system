"""
Skin Disease AI - prediction helpers.
Loads the trained Xception SavedModel, detects/crops the face with OpenCV,
runs inference and returns disease probabilities, an estimated skin type
and product recommendations.
"""
import io
import os

import cv2
import numpy as np
from PIL import Image
import tensorflow.keras as keras
from tensorflow.keras.applications.xception import preprocess_input

CLASSES = ['acne', 'carcinoma', 'eczema', 'keratosis', 'milia', 'rosacea']

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model')
_model = None
_model_failed = False

# Candidate weight locations, in priority order.
_MODEL_CANDIDATES = [
    MODEL_DIR,                                            # SavedModel directory
    os.path.join(BASE_DIR, 'model.h5'),
    os.path.join(BASE_DIR, 'model.keras'),
    os.path.join(BASE_DIR, 'best_model.h5'),
    os.path.join(BASE_DIR, 'best_model.keras'),
]


def _candidate_paths():
    paths = [p for p in _MODEL_CANDIDATES if os.path.exists(p)]
    for root, _dirs, files in os.walk(BASE_DIR):
        if 'skin_env' in root or 'dataset_dir' in root:
            continue
        for name in ('max_acc.index', 'max_acc.data-00000-of-00001'):
            if name in files:
                paths.append(os.path.join(root, 'max_acc'))
    return paths


def get_model():
    global _model, _model_failed
    if _model is not None:
        return _model
    if _model_failed:
        raise FileNotFoundError('No loadable trained model weights found')
    errors = []
    for path in _candidate_paths():
        try:
            _model = keras.models.load_model(path)
            return _model
        except Exception as e:
            errors.append(f'{path}: {e}')
    _model_failed = True
    raise FileNotFoundError(
        'No loadable trained model weights found. ' + ' | '.join(errors))


def _load_cascade(name):
    path = os.path.join(cv2.data.haarcascades, name)
    return cv2.CascadeClassifier(path) if os.path.exists(path) else None


_frontal = _load_cascade('haarcascade_frontalface_default.xml')
_profile = _load_cascade('haarcascade_profileface.xml')


def detect_face(img_bgr):
    """Return cropped face BGR image, or the original image if no face found."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = []
    if _frontal is not None:
        faces = _frontal.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                         minSize=(60, 60))
    if len(faces) == 0 and _profile is not None:
        faces = _profile.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                          minSize=(60, 60))
    if len(faces) == 0:
        return img_bgr, False

    # pick the largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    pad = int(0.25 * max(w, h))
    H, W = img_bgr.shape[:2]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(W, x + w + pad)
    y2 = min(H, y + h + pad)
    return img_bgr[y1:y2, x1:x2], True


def estimate_skin_type(img_bgr):
    """Heuristic skin-type estimate from colour statistics."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    lum = float(np.mean(v))
    sat = float(np.mean(s))
    red_ratio = float(np.mean(img_bgr[:, :, 2]) / (np.mean(img_bgr[:, :, 0]) + 1e-6))

    if lum > 165 and sat < 60:
        return 'Oily'
    if lum < 110 or sat > 110:
        return 'Dry'
    if red_ratio > 1.15:
        return 'Sensitive'
    return 'Normal / Combination'


def predict_image(image_bytes):
    """image_bytes -> dict with results."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Could not read image')

    face_img, face_found = detect_face(img)
    skin_type = estimate_skin_type(face_img)
    face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))

    ranked = _torch_predict(face_pil)
    if ranked is None:
        ranked = _keras_predict(face_pil)

    if ranked is None:
        return {
            'model_available': False,
            'face_detected': face_found,
            'skin_type': skin_type,
            'diagnosis': None,
            'confidence': 0.0,
            'probabilities': [],
            'recommendations': RECOMMENDATIONS['general'],
        }

    top_class, top_prob = ranked[0]

    return {
        'model_available': True,
        'face_detected': face_found,
        'skin_type': skin_type,
        'diagnosis': top_class,
        'confidence': round(top_prob * 100, 2),
        'probabilities': [
            {'class': c, 'percent': round(p * 100, 2)}
            for c, p in ranked
        ],
        'recommendations': RECOMMENDATIONS.get(top_class, RECOMMENDATIONS['general']),
    }


_torch_predictor = None
_torch_tried = False


def _torch_predict(face_pil):
    """Try the PyTorch ResNet-18 model (models/skin_disease.pt)."""
    global _torch_predictor, _torch_tried
    if not _torch_tried:
        _torch_tried = True
        try:
            from ml.predict import Predictor
            _torch_predictor = Predictor()
        except Exception:
            _torch_predictor = None
    if _torch_predictor is None:
        return None
    try:
        return _torch_predictor.predict_pil(face_pil)
    except Exception:
        return None


def _keras_predict(face_pil):
    """Fall back to the original Keras Xception SavedModel in model/."""
    try:
        model = get_model()
    except Exception:
        return None
    pil = face_pil.resize((299, 299))
    x = np.array(pil, dtype=np.float32)
    x = preprocess_input(x)
    probs = model.predict(np.array([x]), verbose=0)[0]
    return sorted(zip(CLASSES, probs.tolist()), key=lambda t: t[1], reverse=True)


RECOMMENDATIONS = {
    'acne': [
        'Gentle salicylic acid (BHA) cleanser',
        'Oil-free, non-comedogenic moisturizer',
        'Benzoyl peroxide or adapalene spot treatment',
        'Sunscreen SPF 30+ (oil-free formula)',
    ],
    'carcinoma': [
        'See a dermatologist immediately - do not delay',
        'Broad-spectrum sunscreen SPF 50 every day',
        'Avoid direct sun exposure 10am-4pm',
        'Annual skin checks and mole mapping',
    ],
    'eczema': [
        'Fragrance-free emollient cream (apply after washing)',
        'Gentle, soap-free cleanser',
        'Topical corticosteroid prescribed by a doctor',
        'Lukewarm showers; avoid hot water and harsh fabrics',
    ],
    'keratosis': [
        'Urea-based or lactic acid body cream',
        'Gently exfoliate 2-3 times per week',
        'Sunscreen on affected areas',
        'Dermatologist visit if lesions persist or change',
    ],
    'milia': [
        'Retinol or retinoid night cream',
        'Oil-free cleanser and moisturizer',
        'Avoid heavy oils and pore-clogging products',
        'Professional extraction by a dermatologist if needed',
    ],
    'rosacea': [
        'Gentle cleanser and mineral (zinc) sunscreen',
        'Green-tinted primer to reduce redness appearance',
        'Avoid triggers: alcohol, spicy food, heat, sun',
        'Azelaic acid or metronidazole gel (consult a doctor)',
    ],
    'general': [
        'Cleanse twice daily with a gentle cleanser',
        'Moisturize every day',
        'Use SPF 30+ sunscreen daily',
        'Stay hydrated and maintain a balanced diet',
    ],
}
