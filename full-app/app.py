"""
DermaCare AI - Flask web app.
Landing, login/register, image check-in (upload or webcam), face analysis,
disease prediction with percentages, skin type estimate, product catalog
with marketplace links, analysis history and a skincare assistant chatbot.
"""
import json
import os
import secrets
from datetime import datetime, timezone
from functools import wraps

from flask import (Flask, jsonify, redirect, render_template, request,
                   send_from_directory, url_for)
from flask_login import (LoginManager, UserMixin, current_user, login_required,
                         login_user, logout_user)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import check_password_hash, generate_password_hash

from predictor import predict_image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dermacare-dev-secret')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(
    BASE_DIR, 'users.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB uploads

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)

    analyses = db.relationship('SkinAnalysis', backref='user',
                               lazy='dynamic', cascade='all, delete-orphan')
    saved_products = db.relationship('SavedProduct', backref='user',
                                     lazy='dynamic', cascade='all, delete-orphan')

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class SkinAnalysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    image_file = db.Column(db.String(255), nullable=True)
    diagnosis = db.Column(db.String(60), nullable=True)
    confidence = db.Column(db.Float, default=0.0)
    probabilities = db.Column(db.Text, default='[]')       # JSON list
    skin_type = db.Column(db.String(60), default='')
    face_detected = db.Column(db.Boolean, default=False)
    model_available = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(
        timezone.utc))

    @property
    def probs(self):
        try:
            return json.loads(self.probabilities or '[]')
        except Exception:
            return []


class Product(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(200), nullable=False)
    brand = db.Column(db.String(120), default='')
    category = db.Column(db.String(60), default='')
    description = db.Column(db.Text, default='')
    skin_types = db.Column(db.Text, default='[]')
    concerns = db.Column(db.Text, default='[]')
    ingredients = db.Column(db.Text, default='[]')
    price = db.Column(db.Integer, default=0)
    currency = db.Column(db.String(8), default='₹')
    rating = db.Column(db.Float, nullable=True)
    fragrance_free = db.Column(db.Boolean, default=False)
    vegan = db.Column(db.Boolean, default=False)
    cruelty_free = db.Column(db.Boolean, default=False)
    suitable_for_sensitive_skin = db.Column(db.Boolean, default=True)
    is_demo = db.Column(db.Boolean, default=True)
    image_url = db.Column(db.String(500), nullable=True)
    amazon_url = db.Column(db.String(500), nullable=True)
    flipkart_url = db.Column(db.String(500), nullable=True)
    availability = db.Column(db.Boolean, default=True)


class SavedProduct(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    product_id = db.Column(db.Integer, db.ForeignKey('product.id'),
                           nullable=False)
    __table_args__ = (db.UniqueConstraint('user_id', 'product_id'),)


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


# ---------------------------------------------------------------- pages

@app.route('/')
def index():
    return render_template('landing.html')


@app.route('/dashboard')
def dashboard():
    return redirect(url_for('analyze'))


@app.route('/register', methods=['GET', 'POST'])
def register():
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')

        if not username or not email or not password:
            error = 'All fields are required.'
        elif len(password) < 6:
            error = 'Password must be at least 6 characters.'
        elif User.query.filter(
                (User.username == username) | (User.email == email)).first():
            error = 'Username or email already registered.'
        else:
            user = User(username=username, email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            login_user(user)
            return redirect(url_for('analyze'))
    return render_template('auth.html', mode='register', error=error)


@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user = User.query.filter_by(username=username).first()
        if user is None or not user.check_password(password):
            error = 'Invalid username or password.'
        else:
            login_user(user)
            return redirect(url_for('analyze'))
    return render_template('auth.html', mode='login', error=error)


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


@app.route('/analyze')
@login_required
def analyze():
    return render_template('analyze.html', username=current_user.username)


@app.route('/history')
@login_required
def history():
    items = (SkinAnalysis.query.filter_by(user_id=current_user.id)
             .order_by(SkinAnalysis.created_at.desc()).all())
    return render_template('history.html', items=items)


@app.route('/result/<int:analysis_id>')
@login_required
def result(analysis_id):
    item = SkinAnalysis.query.filter_by(
        id=analysis_id, user_id=current_user.id).first_or_404()
    ranked = rank_for_analysis(item)
    return render_template('result.html', item=item, products=ranked)


@app.route('/products')
@login_required
def products_page():
    return render_template('products.html')


@app.route('/saved')
@login_required
def saved_page():
    return render_template('products.html', saved_only=True)


# ------------------------------------------------------------- helpers

def product_json(product, user=None):
    saved_ids = {sp.product_id for sp in user.saved_products} if user else set()
    from catalog import marketplace_links
    return {
        'id': product.id, 'name': product.name, 'brand': product.brand,
        'category': product.category, 'description': product.description,
        'price': product.price, 'currency': product.currency,
        'rating': product.rating, 'image_url': product.image_url,
        'fragrance_free': product.fragrance_free, 'vegan': product.vegan,
        'cruelty_free': product.cruelty_free,
        'suitable_for_sensitive_skin': product.suitable_for_sensitive_skin,
        'is_demo': product.is_demo, 'saved': product.id in saved_ids,
        **marketplace_links(product),
    }


def rank_for_analysis(item):
    """Rank catalog products for a stored analysis."""
    from catalog import rank_product
    products = Product.query.filter_by(availability=True).all()
    ranked = []
    for p in products:
        rank = rank_product(p, item.probs, item.skin_type)
        if rank['score'] > 0:
            ranked.append({**product_json(p, current_user),
                           'match_score': rank['score'],
                           'reasons': rank['reasons']})
    ranked.sort(key=lambda x: x['match_score'], reverse=True)
    return ranked


# ------------------------------------------------------------------ API

@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400

    image_bytes = file.read()
    try:
        result = predict_image(image_bytes)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        app.logger.exception('Prediction failed')
        return jsonify({'error': f'Prediction failed: {e}'}), 500

    # persist the analysis + uploaded image for history
    record = SkinAnalysis(
        user_id=current_user.id,
        diagnosis=result.get('diagnosis'),
        confidence=result.get('confidence', 0.0),
        probabilities=json.dumps(result.get('probabilities', [])),
        skin_type=result.get('skin_type', ''),
        face_detected=bool(result.get('face_detected')),
        model_available=bool(result.get('model_available')),
    )
    db.session.add(record)
    db.session.flush()
    ext = os.path.splitext(file.filename or 'skin.jpg')[1].lower()
    if ext not in ('.jpg', '.jpeg', '.png', '.webp', '.bmp'):
        ext = '.jpg'
    fname = f'{current_user.id}_{record.id}{ext}'
    with open(os.path.join(UPLOAD_DIR, fname), 'wb') as fh:
        fh.write(image_bytes)
    record.image_file = fname
    db.session.commit()

    ranked = rank_for_analysis(record)
    result['analysis_id'] = record.id
    result['image_url'] = url_for('uploaded_file', filename=fname)
    result['products'] = ranked[:8]
    return jsonify(result)


@app.route('/uploads/<path:filename>')
@login_required
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route('/api/history')
@login_required
def api_history():
    items = (SkinAnalysis.query.filter_by(user_id=current_user.id)
             .order_by(SkinAnalysis.created_at.desc()).all())
    return jsonify([{
        'id': i.id, 'diagnosis': i.diagnosis, 'confidence': i.confidence,
        'skin_type': i.skin_type, 'face_detected': i.face_detected,
        'model_available': i.model_available,
        'image_url': url_for('uploaded_file', filename=i.image_file)
        if i.image_file else None,
        'created_at': i.created_at.isoformat() if i.created_at else None,
    } for i in items])


@app.route('/api/analysis/<int:analysis_id>')
@login_required
def api_analysis(analysis_id):
    item = SkinAnalysis.query.filter_by(
        id=analysis_id, user_id=current_user.id).first()
    if not item:
        return jsonify({'error': 'Analysis not found'}), 404
    return jsonify({
        'id': item.id, 'diagnosis': item.diagnosis,
        'confidence': item.confidence, 'probabilities': item.probs,
        'skin_type': item.skin_type, 'face_detected': item.face_detected,
        'model_available': item.model_available,
        'image_url': url_for('uploaded_file', filename=item.image_file)
        if item.image_file else None,
        'created_at': item.created_at.isoformat() if item.created_at else None,
        'products': rank_for_analysis(item)[:8],
    })


@app.route('/api/products')
@login_required
def api_products():
    q = Product.query.filter_by(availability=True)
    search = request.args.get('search', '').strip()
    category = request.args.get('category', '').strip()
    if search:
        q = q.filter(Product.name.ilike(f'%{search}%'))
    if category:
        q = q.filter(Product.category == category)
    if request.args.get('vegan') == 'true':
        q = q.filter(Product.vegan.is_(True))
    if request.args.get('fragrance_free') == 'true':
        q = q.filter(Product.fragrance_free.is_(True))
    items = q.order_by(Product.name).all()
    return jsonify([product_json(p, current_user) for p in items])


@app.route('/api/products/saved')
@login_required
def api_saved_products():
    ids = [sp.product_id for sp in current_user.saved_products]
    items = Product.query.filter(Product.id.in_(ids)).all() if ids else []
    return jsonify([product_json(p, current_user) for p in items])


@app.route('/api/products/<int:product_id>/save', methods=['POST', 'DELETE'])
@login_required
def api_save_product(product_id):
    product = db.session.get(Product, product_id)
    if not product:
        return jsonify({'error': 'Product not found'}), 404
    existing = SavedProduct.query.filter_by(
        user_id=current_user.id, product_id=product_id).first()
    if request.method == 'POST':
        if not existing:
            db.session.add(SavedProduct(
                user_id=current_user.id, product_id=product_id))
            db.session.commit()
        return jsonify({'saved': True})
    if existing:
        db.session.delete(existing)
        db.session.commit()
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
    message = (request.json or {}).get('message', '').strip().lower()
    if not message:
        return jsonify({'reply': 'How can I help with your skin routine today?'})

    # product intent
    matched_products = []
    for kw, cat in CONCERN_KEYWORDS.items():
        if kw in message:
            q = Product.query.filter_by(availability=True)
            if cat in ('acne', 'eczema', 'rosacea', 'keratosis', 'milia',
                       'carcinoma'):
                # match by concern
                from catalog import _as_list
                items = [p for p in q.all()
                         if cat in _as_list(p.concerns)]
            else:
                items = q.filter(Product.category == cat).all()
            matched_products = items[:3]
            break

    if matched_products:
        reply = ('Here are a few product ideas from the demo catalog '
                 '(marketplace buttons open searches, not verified listings):')
        return jsonify({'reply': reply,
                        'products': [product_json(p, current_user)
                                     for p in matched_products]})

    if any(w in message for w in ('hello', 'hi', 'hey')):
        return jsonify({'reply': 'Hi! I\'m your skincare guide. I can suggest '
                                'products, explain observations, or point you '
                                'to the photo check-in. What would you like?'})
    if 'analyze' in message or 'check' in message or 'photo' in message \
            or 'scan' in message:
        return jsonify({'reply': 'Upload a clear, well-lit face photo on the '
                                'Analyze page - or use the camera - then tap '
                                '"Check image & analyze".'})
    if 'routine' in message or 'regimen' in message or 'steps' in message:
        return jsonify({'reply': 'Keep it simple: gentle cleanse (AM/PM), '
                                'moisturize, and broad-spectrum SPF 30+ every '
                                'morning. Add one active at a time and patch '
                                'test first.'})
    if 'dermatologist' in message or 'doctor' in message or 'diagnos' in message:
        return jsonify({'reply': 'I\'m not a doctor and can\'t diagnose. For '
                                'persistent, painful, changing or concerning '
                                'symptoms - especially anything suspicious '
                                'for carcinoma - please see a dermatologist.'})
    if 'history' in message or 'previous' in message or 'before' in message:
        return jsonify({'reply': 'Your past check-ins are on the History page '
                                'in the menu - each links to its full results.'})

    reply = ('I can help with product suggestions (try the "Skin quiz" for a '
             'personalized pick, or "recommend something for acne"), routine '
             'tips, or point you to the photo check-in. What do you need?')
    return jsonify({'reply': reply})


@app.route('/api/chat/quiz', methods=['POST'])
@login_required
def api_chat_quiz():
    """Recommend products from skin-quiz answers."""
    from catalog import rank_for_quiz
    answers = request.get_json(silent=True) or {}
    products = Product.query.filter_by(availability=True).all()
    ranked = rank_for_quiz(products, answers)[:6]
    if not ranked:
        return jsonify({
            'reply': 'I could not find close matches in the demo catalog. '
                     'Try the photo check-in on the Analyze page instead.',
            'products': []})
    return jsonify({
        'reply': 'Thanks for sharing! Based on your skin type, concern, '
                 'sensitivity, goal and budget, here are my top picks '
                 '(marketplace buttons open searches, not verified listings):',
        'products': [{**product_json(r['product'], current_user),
                      'match_score': r['score'],
                      'reasons': r['reasons']} for r in ranked],
    })


@app.route('/api/health')
def health():
    return jsonify({'status': 'ok'})


with app.app_context():
    db.create_all()
    from catalog import seed_products
    seed_products(db.session)


if __name__ == '__main__':
    app.run(debug=True, port=5000, use_reloader=False)
