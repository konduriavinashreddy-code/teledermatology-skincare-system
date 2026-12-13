"""DermaCare AI - Vercel demo build.

Same UI and product catalog as the full app, but without TensorFlow,
PyTorch, OpenCV or SQLite (those cannot run inside Vercel's limits).
- /api/predict returns a clearly-labeled DEMO result (no real model).
- Auth is a demo pass-through; the catalog, quiz and chat all work.
"""
import json
import os
import sys
import types
import zlib
from datetime import datetime

from flask import (Flask, abort, jsonify, redirect, render_template,
                   request, send_from_directory, session, url_for)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
import catalog  # noqa: E402

app = Flask(__name__, template_folder='templates', static_folder='static')
app.secret_key = 'dermacare-vercel-demo'

DEMO_USER = types.SimpleNamespace(is_authenticated=True, id=1,
                                  username='demo')


@app.context_processor
def inject_user():
    return {'current_user': DEMO_USER}


# ------------------------------------------------------------- catalog

def _image_url(i):
    if i < len(catalog.PRODUCT_IMAGES):
        return f'/static/products/{catalog.PRODUCT_IMAGES[i]}'
    return None


PRODUCTS = []
for _i, _d in enumerate(catalog.ALL_PRODUCTS):
    PRODUCTS.append(types.SimpleNamespace(**{
        **_d,
        'id': _i + 1,
        'currency': '₹',
        'rating': 4.6,
        'image_url': _image_url(_i),
        'is_demo': True,
        'saved': False,
        'amazon_url': None,
        'flipkart_url': None,
        'availability': True,
    }))

CLASSES = ['acne', 'carcinoma', 'eczema', 'keratosis', 'milia', 'rosacea']


def product_json(p):
    saved_ids = set(session.get('saved_ids', []))
    links = catalog.marketplace_links(p)
    return {
        'id': p.id, 'name': p.name, 'brand': p.brand,
        'category': p.category, 'description': p.description,
        'price': p.price, 'currency': p.currency, 'rating': p.rating,
        'image_url': p.image_url, 'fragrance_free': p.fragrance_free,
        'vegan': p.vegan, 'cruelty_free': p.cruelty_free,
        'suitable_for_sensitive_skin': p.suitable_for_sensitive_skin,
        'is_demo': True, 'saved': p.id in saved_ids, **links,
    }


def ranked_products(probs_dict, skin_type='normal'):
    ranked = []
    for p in PRODUCTS:
        r = catalog.rank_product(p, probs_dict, skin_type)
        if r['score'] > 0:
            ranked.append({**product_json(p), 'match_score': r['score'],
                           'reasons': r['reasons']})
    ranked.sort(key=lambda x: x['match_score'], reverse=True)
    return ranked


def demo_probabilities(seed):
    """Deterministic demo distribution - varies per uploaded image."""
    top = CLASSES[seed % len(CLASSES)]
    top_pct = 55.0 + (seed % 40)
    others = [c for c in CLASSES if c != top]
    weights = [(seed // (i + 3)) % 7 + 1 for i in range(len(others))]
    total_w = sum(weights)
    rem = 100.0 - top_pct
    probs = [{'class': top, 'percent': round(top_pct, 1)}]
    for c, w in zip(others, weights):
        probs.append({'class': c,
                      'percent': round(rem * w / total_w, 1)})
    probs.sort(key=lambda x: x['percent'], reverse=True)
    probs[-1]['percent'] = round(
        100.0 - sum(p['percent'] for p in probs[:-1]), 1)
    return probs


# ------------------------------------------------------------- pages

@app.route('/')
def index():
    return render_template('landing.html')


@app.route('/dashboard')
def dashboard():
    return redirect(url_for('analyze'))


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        return redirect(url_for('analyze'))
    return render_template('auth.html', mode='register', error=None)


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        return redirect(url_for('analyze'))
    return render_template('auth.html', mode='login', error=None)


@app.route('/logout')
def logout():
    return redirect(url_for('index'))


@app.route('/analyze')
def analyze():
    return render_template('analyze.html', username='demo')


@app.route('/history')
def history():
    return render_template('history.html', items=[])


@app.route('/result/<int:analysis_id>')
def result(analysis_id):
    probs = demo_probabilities(analysis_id * 37 + 11)
    item = types.SimpleNamespace(
        id=analysis_id, created_at=datetime.now(),
        confidence=probs[0]['percent'], diagnosis=probs[0]['class'],
        probs=probs, skin_type='normal', face_detected=False,
        model_available=False, image_file=None)
    ranked = ranked_products({p['class']: p['percent'] for p in probs})[:8]
    return render_template('result.html', item=item, products=ranked)


@app.route('/products')
def products_page():
    return render_template('products.html')


@app.route('/saved')
def saved_page():
    return render_template('products.html', saved_only=True)


@app.route('/uploads/<path:filename>')
def uploaded_file(filename):
    abort(404)


# ------------------------------------------------------------- API

@app.route('/api/predict', methods=['POST'])
def api_predict():
    f = request.files.get('image')
    blob = f.read() if f else b'demo'
    probs = demo_probabilities(zlib.crc32(blob) % 100000)
    top = probs[0]
    ranked = ranked_products({p['class']: p['percent']
                              for p in probs})[:8]
    return jsonify({
        'diagnosis': top['class'],
        'confidence': top['percent'],
        'probabilities': probs,
        'skin_type': 'normal',
        'face_detected': False,
        'model_available': False,
        'recommendations': [],
        'products': ranked,
        'analysis_id': None,
        'image_url': None,
    })


@app.route('/api/history')
def api_history():
    return jsonify([])


@app.route('/api/analysis/<int:analysis_id>')
def api_analysis(analysis_id):
    probs = demo_probabilities(analysis_id * 37 + 11)
    return jsonify({
        'id': analysis_id, 'diagnosis': probs[0]['class'],
        'confidence': probs[0]['percent'], 'probabilities': probs,
        'skin_type': 'normal', 'face_detected': False,
        'model_available': False, 'image_url': None,
        'created_at': datetime.now().isoformat(),
        'products': ranked_products({p['class']: p['percent']
                                     for p in probs})[:8],
    })


@app.route('/api/products')
def api_products():
    q = request.args.get('search', '').strip().lower()
    cat = request.args.get('category', '').strip()
    vegan = request.args.get('vegan') == 'true'
    ff = request.args.get('fragrance_free') == 'true'
    items = PRODUCTS
    if q:
        items = [p for p in items
                 if q in (p.name + ' ' + p.brand + ' ' + p.description).lower()]
    if cat:
        items = [p for p in items if p.category == cat]
    if vegan:
        items = [p for p in items if p.vegan]
    if ff:
        items = [p for p in items if p.fragrance_free]
    return jsonify([product_json(p) for p in items])


@app.route('/api/products/saved')
def api_saved_products():
    ids = set(session.get('saved_ids', []))
    return jsonify([product_json(p) for p in PRODUCTS if p.id in ids])


@app.route('/api/products/<int:product_id>/save', methods=['POST', 'DELETE'])
def api_save_product(product_id):
    saved = session.get('saved_ids', [])
    if request.method == 'POST':
        if product_id not in saved:
            saved.append(product_id)
        session['saved_ids'] = saved
        return jsonify({'saved': True})
    session['saved_ids'] = [i for i in saved if i != product_id]
    return jsonify({'saved': False})


# ------------------------------------------------------------- chatbot

CONCERN_KEYWORDS = {
    'acne': 'acne', 'pimple': 'acne', 'breakout': 'acne', 'zit': 'acne',
    'eczema': 'eczema', 'rash': 'eczema', 'dermatitis': 'eczema',
    'rosacea': 'rosacea', 'redness': 'rosacea', 'flushing': 'rosacea',
    'keratosis': 'keratosis', 'rough skin': 'keratosis', 'bumpy': 'keratosis',
    'milia': 'milia', 'white bumps': 'milia',
    'carcinoma': 'carcinoma', 'mole': 'carcinoma', 'cancer': 'carcinoma',
    'spot': 'dark spot care', 'dark spot': 'dark spot care',
    'pigmentation': 'dark spot care', 'wrinkle': 'eye care',
    'fine line': 'serum', 'dry': 'moisturizer', 'oily': 'face wash',
    'sunscreen': 'sunscreen', 'spf': 'sunscreen', 'sun protection': 'sunscreen',
}


@app.route('/api/chat', methods=['POST'])
def api_chat():
    message = (request.get_json(silent=True) or {}).get('message', '')
    message = message.strip().lower()
    if not message:
        return jsonify({'reply': 'How can I help with your skin routine today?'})

    matched = []
    for kw, cat in CONCERN_KEYWORDS.items():
        if kw in message:
            if cat in ('acne', 'eczema', 'rosacea', 'keratosis', 'milia',
                       'carcinoma'):
                matched = [p for p in PRODUCTS
                           if cat in catalog._as_list(p.concerns)][:3]
            else:
                matched = [p for p in PRODUCTS
                           if p.category == cat][:3]
            break

    if matched:
        return jsonify({
            'reply': 'Here are a few product ideas from the demo catalog '
                     '(marketplace buttons open searches, not verified '
                     'listings):',
            'products': [product_json(p) for p in matched]})

    if any(w in message for w in ('hello', 'hi', 'hey')):
        return jsonify({'reply': 'Hi! I\'m your skincare guide. Try the '
                                '"Skin quiz" for personalized picks, or '
                                'ask about routines and observations.'})
    if 'analyze' in message or 'check' in message or 'photo' in message:
        return jsonify({'reply': 'Upload a photo on the Analyze page and '
                                'tap "Check image & analyze". This demo '
                                'build returns sample observations only.'})
    if 'routine' in message or 'regimen' in message or 'steps' in message:
        return jsonify({'reply': 'Keep it simple: gentle cleanse (AM/PM), '
                                'moisturize, and broad-spectrum SPF 30+ '
                                'every morning.'})
    if 'dermatologist' in message or 'doctor' in message \
            or 'diagnos' in message:
        return jsonify({'reply': 'I\'m not a doctor and can\'t diagnose. '
                                'See a dermatologist for persistent or '
                                'concerning symptoms.'})
    if 'history' in message or 'previous' in message:
        return jsonify({'reply': 'The demo build does not persist history. '
                                'The full version stores every check-in.'})
    return jsonify({'reply': 'I can suggest products (try the "Skin quiz" '
                             'or "products for acne"), share routine tips, '
                             'or explain the photo check-in. What next?'})


@app.route('/api/chat/quiz', methods=['POST'])
def api_chat_quiz():
    answers = request.get_json(silent=True) or {}
    ranked = catalog.rank_for_quiz(PRODUCTS, answers)[:6]
    if not ranked:
        return jsonify({'reply': 'No close matches in the demo catalog.',
                        'products': []})
    return jsonify({
        'reply': 'Thanks for sharing! Based on your answers, here are my '
                 'top picks (marketplace buttons open searches, not '
                 'verified listings):',
        'products': [{**product_json(r['product']),
                      'match_score': r['score'],
                      'reasons': r['reasons']} for r in ranked]})


@app.route('/api/health')
def health():
    return jsonify({'status': 'ok', 'mode': 'vercel-demo'})


if __name__ == '__main__':
    app.run(debug=True,
            port=int(os.environ.get('PORT', 5001)))
