"""
Product catalog and recommendation ranking for DermaCare AI.

Products are demo catalog entries (clearly labeled). Marketplace buttons
open Amazon/Flipkart *search* pages - they are not verified listings.
Ranking is driven by the model's disease probabilities: products whose
`concerns` match high-probability conditions score higher.
"""
import json
import os
import zlib
from urllib.parse import quote_plus

# Concern keys match the classifier classes in predictor.CLASSES
CONCERNS = ['acne', 'carcinoma', 'eczema', 'keratosis', 'milia', 'rosacea',
            'general']
SKIN_TYPES = ['oily', 'dry', 'sensitive', 'normal', 'combination', 'all']
CATEGORIES = ['cleanser', 'face wash', 'moisturizer', 'sunscreen', 'serum',
              'acne care', 'toner', 'dark spot care', 'eye care', 'lip care',
              'body care']

DEMO_PRODUCTS = [
    {"name": "Gentle Daily Cleanser (Demo)", "brand": "DermaCare Demo",
     "category": "cleanser",
     "description": "A soft daily cleanser for comfort-minded skin routines. Fragrance-free and kind to reactive skin.",
     "skin_types": ["all", "dry", "sensitive"], "concerns": ["eczema", "rosacea", "general"],
     "ingredients": ["glycerin", "panthenol"],
     "suitable_for_sensitive_skin": True, "fragrance_free": True,
     "vegan": True, "cruelty_free": True, "price": 399},
    {"name": "Oil-Control Foaming Wash (Demo)", "brand": "GlowLab Demo",
     "category": "face wash",
     "description": "A lightweight gel facial wash for combination and oily-looking skin.",
     "skin_types": ["oily", "combination"], "concerns": ["acne", "rosacea"],
     "ingredients": ["salicylic acid", "tea tree"],
     "suitable_for_sensitive_skin": False, "fragrance_free": False,
     "vegan": True, "cruelty_free": True, "price": 459},
    {"name": "Barrier Repair Cream (Demo)", "brand": "BareSkin Demo",
     "category": "moisturizer",
     "description": "A ceramide-led moisturizer for dry or sensitive-feeling skin.",
     "skin_types": ["dry", "combination", "all"], "concerns": ["eczema", "keratosis"],
     "ingredients": ["ceramides", "squalane"],
     "suitable_for_sensitive_skin": True, "fragrance_free": True,
     "vegan": True, "cruelty_free": True, "price": 549},
    {"name": "Broad-Spectrum Sunscreen SPF 30+ (Demo)", "brand": "DermaCare Demo",
     "category": "sunscreen",
     "description": "Daily SPF protection - important for pigmentation, rosacea and overall skin health.",
     "skin_types": ["all"], "concerns": ["carcinoma", "rosacea", "milia", "keratosis"],
     "ingredients": ["zinc oxide", "niacinamide"],
     "suitable_for_sensitive_skin": True, "fragrance_free": True,
     "vegan": False, "cruelty_free": True, "price": 699},
    {"name": "Hydrating Serum (Demo)", "brand": "Bloom Ritual Demo",
     "category": "serum",
     "description": "A hydration-focused serum that supports comfort and smoothness.",
     "skin_types": ["all", "dry", "combination"], "concerns": ["eczema", "keratosis", "general"],
     "ingredients": ["hyaluronic acid", "panthenol"],
     "suitable_for_sensitive_skin": True, "fragrance_free": True,
     "vegan": True, "cruelty_free": True, "price": 799},
    {"name": "Targeted Acne Gel (Demo)", "brand": "SpotClear Demo",
     "category": "acne care",
     "description": "A spot-care gel category for visible breakout-prone areas.",
     "skin_types": ["oily", "combination"], "concerns": ["acne"],
     "ingredients": ["salicylic acid", "benzoyl peroxide"],
     "suitable_for_sensitive_skin": False, "fragrance_free": True,
     "vegan": False, "cruelty_free": True, "price": 629},
    {"name": "Tone Renewal Essence (Demo)", "brand": "Dew & Care Demo",
     "category": "toner",
     "description": "A lightweight toner that may support prep and hydration.",
     "skin_types": ["all", "combination", "dry"], "concerns": ["rosacea", "eczema", "general"],
     "ingredients": ["rose water", "witch hazel"],
     "suitable_for_sensitive_skin": True, "fragrance_free": False,
     "vegan": True, "cruelty_free": True, "price": 489},
    {"name": "Brightening Spot Treatment (Demo)", "brand": "Luma Skin Demo",
     "category": "dark spot care",
     "description": "A brightening-targeted treatment for visible pigmentation concerns.",
     "skin_types": ["all", "combination"], "concerns": ["keratosis", "carcinoma", "milia"],
     "ingredients": ["niacinamide", "vitamin C"],
     "suitable_for_sensitive_skin": True, "fragrance_free": True,
     "vegan": True, "cruelty_free": True, "price": 899},
    {"name": "Eye Comfort Gel (Demo)", "brand": "SoftContour Demo",
     "category": "eye care",
     "description": "A gentle eye-care option for smooth, hydrated-feeling under-eyes.",
     "skin_types": ["all", "dry"], "concerns": ["milia", "general"],
     "ingredients": ["peptides", "hyaluronic acid"],
     "suitable_for_sensitive_skin": True, "fragrance_free": True,
     "vegan": True, "cruelty_free": True, "price": 749},
    {"name": "Silky Lip Repair Balm (Demo)", "brand": "Velvet Bloom Demo",
     "category": "lip care",
     "description": "A comforting lip formula for dryness and barrier support.",
     "skin_types": ["all"], "concerns": ["general"],
     "ingredients": ["shea butter", "vitamin E"],
     "suitable_for_sensitive_skin": True, "fragrance_free": False,
     "vegan": True, "cruelty_free": True, "price": 259},
    {"name": "Soothing Body Lotion (Demo)", "brand": "Everyday Care Demo",
     "category": "body care",
     "description": "A hydrating body-care option for daily comfort and skin softness.",
     "skin_types": ["all", "dry"], "concerns": ["keratosis", "eczema", "general"],
     "ingredients": ["glycerin", "aloe vera"],
     "suitable_for_sensitive_skin": True, "fragrance_free": False,
     "vegan": True, "cruelty_free": True, "price": 419},
    {"name": "Microexfoliating Polish (Demo)", "brand": "Fine Texture Demo",
     "category": "cleanser",
     "description": "A gentle exfoliating polish for texture-focused routines.",
     "skin_types": ["normal", "combination"], "concerns": ["keratosis", "milia", "general"],
     "ingredients": ["lactic acid", "rice powder"],
     "suitable_for_sensitive_skin": False, "fragrance_free": True,
     "vegan": True, "cruelty_free": True, "price": 579},
]


# ---------------------------------------------------------------------------
# Extended catalog. Real product photos live in static/products/ (fetched by
# fetch_product_images.py). Generated entries give the directory ~100 items.
# ---------------------------------------------------------------------------

def _product_images():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     'static', 'products')
    try:
        return sorted(
            f for f in os.listdir(d)
            if f.startswith('prod_')
            and f.lower().endswith(('.jpg', '.jpeg', '.png')))
    except OSError:
        return []


PRODUCT_IMAGES = _product_images()

BRANDS = ['DermaCare Demo', 'GlowLab Demo', 'BareSkin Demo', 'Bloom Ritual Demo',
          'Dew & Care Demo', 'Luma Skin Demo', 'SoftContour Demo',
          'Velvet Bloom Demo', 'Everyday Care Demo', 'Fine Texture Demo',
          'Botanica Demo', 'Nordic Skin Demo', 'Aurora Derma Demo',
          'Sage & Stone Demo']

# Per-category template: name list + shared attributes. Ingredients rotate
# through the pool, descriptions cycle, prices are deterministic per name.
CATEGORY_SPECS = {
    'cleanser': {
        'names': ['Creamy Oat Cleanser', 'Micellar Purifying Water',
                  'Amino Acid Foam Wash', 'Hydrating Gel Cleanser',
                  'Sensitive Skin Cream Wash', 'Refreshing Cucumber Cleanser',
                  'Soft Enzyme Polish', 'Clarifying Charcoal Wash',
                  'Milky Lotion Cleanser', 'Gentle Foam Cleanser',
                  'Rosehip Cleansing Balm', 'Sea Salt Exfoliating Wash',
                  'Vitamin E Cream Cleanser'],
        'concerns': ['eczema', 'rosacea', 'general'],
        'skin_types': ['all', 'dry', 'sensitive'],
        'ingredients': ['glycerin', 'panthenol', 'oat extract', 'ceramides',
                        'aloe vera', 'niacinamide', 'green tea'],
        'descs': [
            'A gentle daily cleanser that removes dirt and makeup without stripping moisture.',
            'A mild cleansing formula designed for comfort-focused routines.',
            'A soft wash for reactive-feeling skin; rinse with lukewarm water.'],
        'flags': {'suitable_for_sensitive_skin': True, 'fragrance_free': True,
                  'vegan': True, 'cruelty_free': True},
        'price': (249, 549),
    },
    'face wash': {
        'names': ['Purifying Gel Face Wash', 'Tea Tree Blemish Wash',
                  'Mattifying Mud Wash', 'Vitamin C Brightening Wash',
                  'Neem & Tulsi Purifying Wash', 'Daily Detox Face Wash',
                  'Aloe Vera Gel Wash', 'Salicylic Acid Face Wash',
                  'Balance Control Face Wash', 'Charcoal Detox Wash',
                  'Cucumber Mint Foaming Wash', 'Probiotic Balance Wash',
                  'Green Apple Clarifying Wash'],
        'concerns': ['acne', 'rosacea'],
        'skin_types': ['oily', 'combination'],
        'ingredients': ['salicylic acid', 'tea tree', 'niacinamide',
                        'charcoal', 'vitamin C', 'aloe vera'],
        'descs': [
            'A lightweight gel wash for combination and oily-looking skin.',
            'A refreshing daily wash that helps skin feel clean and balanced.',
            'A targeted wash for breakout-prone areas; use once or twice daily.'],
        'flags': {'suitable_for_sensitive_skin': False, 'fragrance_free': False,
                  'vegan': True, 'cruelty_free': True},
        'price': (299, 599),
    },
    'moisturizer': {
        'names': ['Ceramide Daily Moisturizer', 'Hyaluronic Cloud Cream',
                  'Shea Butter Rich Cream', 'Oil-Free Gel Moisturizer',
                  'Colloidal Oat Cream', 'Peptide Firming Cream',
                  'Cica Calm Moisturizer', 'Lightweight Daily Lotion',
                  'Overnight Repair Balm', 'Ceramide Gel Cream',
                  'Avocado Rich Moisturizer', 'Centella Barrier Cream',
                  'SPF-Free Day Cream'],
        'concerns': ['eczema', 'keratosis', 'general'],
        'skin_types': ['all', 'dry', 'combination'],
        'ingredients': ['ceramides', 'squalane', 'hyaluronic acid',
                        'shea butter', 'colloidal oatmeal', 'peptides'],
        'descs': [
            'A comfortable moisturizer that supports hydration and barrier comfort.',
            'A rich-but-breathable cream for dry or tight-feeling skin.',
            'A daily lotion that helps skin feel soft and supple.'],
        'flags': {'suitable_for_sensitive_skin': True, 'fragrance_free': True,
                  'vegan': True, 'cruelty_free': True},
        'price': (349, 749),
    },
    'sunscreen': {
        'names': ['SPF 50 Mineral Sunscreen', 'SPF 30 Gel Sunscreen',
                  'Tinted Sunscreen SPF 40', 'Water-Resistant Sports SPF 50',
                  'Gentle Kids SPF 50', 'Mattifying SPF 50+',
                  'Daily UV Defense Mist', 'SPF 45 Face Fluid',
                  'Sensitive Skin SPF 50 Cream', 'Invisible SPF 50 Fluid',
                  'Aloe Soothing Sunscreen', 'Anti-Aging SPF 30',
                  'Matte Finish SPF 50'],
        'concerns': ['carcinoma', 'rosacea', 'milia', 'keratosis'],
        'skin_types': ['all'],
        'ingredients': ['zinc oxide', 'niacinamide', 'avobenzone',
                        'titanium dioxide', 'antioxidants'],
        'descs': [
            'Broad-spectrum daily SPF protection for face and body.',
            'A lightweight sunscreen that layers well under makeup.',
            'Daily sun protection - important for pigmentation and overall skin health.'],
        'flags': {'suitable_for_sensitive_skin': True, 'fragrance_free': True,
                  'vegan': False, 'cruelty_free': True},
        'price': (449, 999),
    },
    'serum': {
        'names': ['Vitamin C Glow Serum', 'Niacinamide 10% Serum',
                  'Retinol Night Serum', 'Hyaluronic Plump Serum',
                  'Peptide Firming Serum', 'Azelaic Acid Serum',
                  'Centella Calming Serum', 'Tranexamic Brightening Serum',
                  'Squalane Repair Serum', 'Ferulic Vitamin C Serum',
                  'Copper Peptide Serum', 'Kakadu Plum Serum',
                  'PHA Gentle Exfoliating Serum'],
        'concern_sets': [['eczema', 'general'], ['keratosis', 'milia', 'carcinoma'],
                         ['acne'], ['rosacea', 'eczema'], ['general'],
                         ['keratosis', 'carcinoma'], ['acne', 'general'],
                         ['milia', 'general'], ['rosacea', 'general']],
        'skin_types': ['all', 'dry', 'combination', 'oily'],
        'ingredients': ['vitamin C', 'niacinamide', 'retinol',
                        'hyaluronic acid', 'peptides', 'azelaic acid',
                        'centella', 'tranexamic acid', 'squalane'],
        'descs': [
            'A targeted treatment serum for a specific skin concern.',
            'A concentrated serum - introduce slowly, a few drops at night.',
            'A lightweight serum that layers under moisturizer and SPF.'],
        'flags': {'suitable_for_sensitive_skin': False, 'fragrance_free': True,
                  'vegan': True, 'cruelty_free': True},
        'price': (549, 1499),
    },
    'acne care': {
        'names': ['Benzoyl Peroxide Spot Treatment', 'Salicylic Acid Spot Gel',
                  'Tea Tree Spot Corrector', 'Sulfur Breakout Mask',
                  'Overnight Blemish Patch', 'Clarifying Spot Roller',
                  'Azelaic Blemish Serum', 'Acne Control Cleansing Pads',
                  'Overnight Acne Drying Lotion', 'Adapalene Gel',
                  'Sulfur Spot Stick', 'Probiotic Acne Serum',
                  'Oil-Control Spot Powder'],
        'concerns': ['acne'],
        'skin_types': ['oily', 'combination'],
        'ingredients': ['benzoyl peroxide', 'salicylic acid', 'tea tree',
                        'sulfur', 'azelaic acid', 'niacinamide'],
        'descs': [
            'A targeted spot-care formula for breakout-prone areas.',
            'A concentrated treatment - apply only where needed.',
            'A clarifying option for occasional blemish-prone spots.'],
        'flags': {'suitable_for_sensitive_skin': False, 'fragrance_free': True,
                  'vegan': False, 'cruelty_free': True},
        'price': (299, 799),
    },
    'toner': {
        'names': ['Rose Water Toner', 'Witch Hazel Astringent Toner',
                  'Green Tea Balancing Toner', 'Centella Soothing Toner',
                  'Pore-Minimizing Toner', 'Hydrating Cucumber Mist',
                  'Rice Water Essence Toner', 'Glycolic Glow Toner',
                  'Hyaluronic Acid Toner', 'Chamomile Calming Toner',
                  'Pore Refine Astringent', 'Aloe Hydrating Mist'],
        'concerns': ['rosacea', 'eczema', 'general'],
        'skin_types': ['all', 'combination', 'dry'],
        'ingredients': ['rose water', 'witch hazel', 'green tea',
                        'centella', 'rice extract', 'glycerin'],
        'descs': [
            'A light prep step that may support hydration and balance.',
            'A refreshing toner for the middle of your routine.',
            'A gentle essence-toner hybrid for daily prep.'],
        'flags': {'suitable_for_sensitive_skin': True, 'fragrance_free': False,
                  'vegan': True, 'cruelty_free': True},
        'price': (249, 599),
    },
    'dark spot care': {
        'names': ['Vitamin C Dark Spot Serum', 'Niacinamide Pigment Corrector',
                  'Tranexamic Acid Cream', 'Alpha Arbutin Spot Gel',
                  'Licorice Root Brightening Cream', 'AHA Pigment Polish',
                  'Dark Spot Correcting Pads', 'Melanin-Inhibit Night Cream',
                  'Kojic Acid Cream', 'Glutathione Brightening Serum',
                  'Dark Spot Peel Pads', 'Vitamin B3 Corrector'],
        'concerns': ['keratosis', 'carcinoma', 'milia'],
        'skin_types': ['all', 'combination'],
        'ingredients': ['niacinamide', 'vitamin C', 'tranexamic acid',
                        'alpha arbutin', 'licorice root', 'glycolic acid'],
        'descs': [
            'A targeted treatment for visible pigmentation concerns.',
            'A brightening-focused formula; always pair with SPF by day.',
            'A pigment-correcting option for uneven-looking tone.'],
        'flags': {'suitable_for_sensitive_skin': True, 'fragrance_free': True,
                  'vegan': True, 'cruelty_free': True},
        'price': (449, 1299),
    },
    'eye care': {
        'names': ['Caffeine Eye Serum', 'Peptide Eye Cream',
                  'Hyaluronic Eye Gel', 'Retinol Eye Cream',
                  'Brightening Eye Cream', 'Depuffing Eye Roller',
                  'Ceramide Eye Balm', 'Vitamin K Eye Cream',
                  'Cucumber Eye Gel', 'Argan Eye Cream',
                  'Brightening Eye Serum', 'Soothing Eye Balm'],
        'concerns': ['milia', 'general'],
        'skin_types': ['all', 'dry'],
        'ingredients': ['caffeine', 'peptides', 'hyaluronic acid',
                        'retinol', 'vitamin K', 'ceramides'],
        'descs': [
            'A gentle eye-care option for smooth, hydrated-feeling under-eyes.',
            'A lightweight formula made for the delicate eye area.',
            'Apply a small amount with a light tapping motion.'],
        'flags': {'suitable_for_sensitive_skin': True, 'fragrance_free': True,
                  'vegan': True, 'cruelty_free': True},
        'price': (349, 999),
    },
    'lip care': {
        'names': ['SPF Lip Balm', 'Hyaluronic Lip Mask',
                  'Peppermint Lip Scrub', 'Overnight Lip Sleeping Mask',
                  'Vitamin E Lip Butter', 'Tinted Lip Balm SPF 15',
                  'Ceramide Lip Repair', 'Cooling Lip Gel', 'Vanilla Lip Mask',
                  'SPF 30 Lip Treatment', 'Rosehip Lip Scrub',
                  'Overnight Lip Plump'],
        'concerns': ['general'],
        'skin_types': ['all'],
        'ingredients': ['shea butter', 'vitamin E', 'hyaluronic acid',
                        'ceramides', 'peppermint', 'beeswax'],
        'descs': [
            'A comforting lip formula for dryness and barrier support.',
            'Keep lips comfortable through the day or overnight.',
            'A small but mighty step in any routine.'],
        'flags': {'suitable_for_sensitive_skin': True, 'fragrance_free': False,
                  'vegan': True, 'cruelty_free': True},
        'price': (149, 499),
    },
    'body care': {
        'names': ['Shea Body Butter', 'Ceramide Body Cream',
                  'AHA Body Lotion', 'Cica Soothing Body Wash',
                  'Urea Foot Cream', 'Mango Body Butter',
                  'Aloe Vera Body Gel', 'Niacinamide Body Lotion',
                  'Coconut Body Oil', 'Hyaluronic Body Serum',
                  'Exfoliating Body Polish', 'Calendula Body Cream'],
        'concerns': ['keratosis', 'eczema', 'general'],
        'skin_types': ['all', 'dry'],
        'ingredients': ['shea butter', 'ceramides', 'lactic acid',
                        'centella', 'urea', 'aloe vera', 'niacinamide'],
        'descs': [
            'A hydrating body-care option for daily comfort and skin softness.',
            'A rich body formula for dry, rough-feeling skin.',
            'Keep the body routine simple: cleanse, moisturize, protect.'],
        'flags': {'suitable_for_sensitive_skin': True, 'fragrance_free': False,
                  'vegan': True, 'cruelty_free': True},
        'price': (299, 899),
    },
}


def _crc(text):
    return zlib.crc32(text.encode('utf-8'))


def _generated_products():
    out = []
    gidx = 0
    for cat, spec in CATEGORY_SPECS.items():
        concern_src = spec.get('concern_sets') or [spec['concerns']]
        pool = spec['ingredients']
        descs = spec['descs']
        lo, hi = spec['price']
        for j, name in enumerate(spec['names']):
            h = _crc(name)
            out.append({
                'name': name,
                'brand': BRANDS[gidx % len(BRANDS)],
                'category': cat,
                'description': descs[j % len(descs)],
                'skin_types': spec['skin_types'],
                'concerns': concern_src[j % len(concern_src)],
                'ingredients': [pool[h % len(pool)],
                                pool[(h // 7 + j) % len(pool)]],
                'suitable_for_sensitive_skin':
                    spec['flags']['suitable_for_sensitive_skin'],
                'fragrance_free': h % 4 != 0,
                'vegan': spec['flags']['vegan'],
                'cruelty_free': spec['flags']['cruelty_free'],
                'price': lo + (h % (hi - lo)),
            })
            gidx += 1
    return out


ALL_PRODUCTS = DEMO_PRODUCTS + _generated_products()


def seed_products(db):
    """Insert catalog products if missing; backfill photos."""
    from app import Product
    existing = {p.name: p for p in db.query(Product).all()}
    for i, data in enumerate(ALL_PRODUCTS):
        image_url = (f'/static/products/{PRODUCT_IMAGES[i]}'
                     if i < len(PRODUCT_IMAGES) else None)
        if data['name'] in existing:
            row = existing[data['name']]
            if image_url and not row.image_url:
                row.image_url = image_url
            continue
        row = {**data, 'image_url': image_url, 'rating': 4.6,
               'currency': '₹', 'is_demo': True, 'availability': True}
        for key in ('skin_types', 'concerns', 'ingredients'):
            row[key] = json.dumps(row[key])
        db.add(Product(**row))
    db.commit()


def marketplace_links(product):
    query = quote_plus(f"{product.brand} {product.name}")
    return {
        'amazon_url': product.amazon_url
        or f'https://www.amazon.in/s?k={query}',
        'flipkart_url': product.flipkart_url
        or f'https://www.flipkart.com/search?q={query}',
    }


def _as_list(value):
    if isinstance(value, list):
        return value
    try:
        return json.loads(value or '[]')
    except Exception:
        return []


def normalize_skin_type(skin_type):
    """Map the app's skin-type label to a catalog key."""
    s = (skin_type or '').lower()
    if 'oily' in s:
        return 'oily'
    if 'dry' in s:
        return 'dry'
    if 'sensitive' in s:
        return 'sensitive'
    if 'combination' in s:
        return 'combination'
    if 'normal' in s:
        return 'normal'
    return 'all'


def rank_product(product, probabilities, skin_type):
    """Score a product against the model's disease probabilities.

    probabilities: {class_name: percent (0-100)} or list of dicts.
    Returns {'score': int, 'reasons': [...], 'links': {...}}.
    """
    if isinstance(probabilities, list):
        probs = {p['class']: p['percent'] for p in probabilities}
    else:
        probs = probabilities or {}

    concerns = _as_list(product.concerns)
    skin_types = _as_list(product.skin_types)

    matched = []
    match_weight = 0.0
    for concern in concerns:
        pct = probs.get(concern, 0)
        if pct >= 15:  # only count concerns the model actually sees
            matched.append(concern)
            match_weight += pct

    st = normalize_skin_type(skin_type)
    skin_match = st in skin_types or 'all' in skin_types
    sensitive = 'sensitive' in st
    safety_match = (not sensitive) or product.suitable_for_sensitive_skin

    # relevance = how much of the model's total probability mass this
    # product's concerns cover (0-1), so scores spread instead of pinning at 100
    total = sum(probs.values()) or 100.0
    relevance = min(match_weight / total, 1.0)

    score = round(
        100 * (0.60 * relevance
               + 0.15 * (1 if matched else 0)
               + 0.15 * (1 if skin_match else 0)
               + 0.10 * (1 if safety_match else 0))
    ) if (matched or skin_match) else 0

    reasons = []
    if matched:
        reasons.append('Matches: ' + ', '.join(m.replace('_', ' ') for m in matched))
    if skin_match:
        reasons.append('Listed for this estimated skin type')
    if sensitive and product.suitable_for_sensitive_skin:
        reasons.append('Suitable for sensitive skin')
    if product.fragrance_free:
        reasons.append('Fragrance-free')

    return {'score': score, 'reasons': reasons,
            'links': marketplace_links(product)}


# ---------------------------------------------------------------------------
# Skin quiz recommendation (chatbot). Maps quiz answers onto catalog fields.
# ---------------------------------------------------------------------------

# concern -> ({concern_key: weight}, [boosted categories])
QUIZ_CONCERN_MAP = {
    'acne': ({'acne': 3.0, 'general': 0.5}, ['acne care', 'face wash']),
    'eczema': ({'eczema': 3.0, 'general': 0.5},
               ['moisturizer', 'cleanser', 'body care']),
    'rosacea': ({'rosacea': 3.0, 'general': 0.5},
                ['cleanser', 'toner', 'sunscreen']),
    'dryness': ({'eczema': 2.0, 'general': 1.5},
                ['moisturizer', 'lip care', 'body care']),
    'pigmentation': ({'keratosis': 2.0, 'milia': 1.5, 'carcinoma': 1.0},
                     ['dark spot care', 'serum']),
    'aging': ({'milia': 1.5, 'general': 1.0, 'keratosis': 1.0},
              ['serum', 'eye care', 'moisturizer']),
    'general': ({'general': 2.0}, []),
}

QUIZ_GOAL_CATS = {
    'hydration': ['moisturizer', 'serum', 'toner'],
    'brightening': ['dark spot care', 'serum', 'toner'],
    'clarity': ['acne care', 'face wash', 'toner'],
    'soothing': ['toner', 'cleanser', 'moisturizer'],
    'anti_aging': ['serum', 'eye care', 'moisturizer'],
}

BUDGET_LIMITS = {'low': 600, 'mid': 1200, 'high': 10 ** 9}


def rank_for_quiz(products, answers):
    """Score catalog products against skin-quiz answers.

    answers: {skin_type, concern, sensitivity, goal, budget}
    Returns [{'product', 'score', 'reasons'}] sorted best-first.
    """
    skin = normalize_skin_type(answers.get('skin_type', ''))
    sensitive = (skin == 'sensitive'
                 or answers.get('sensitivity') in ('very', 'sometimes'))
    weights, concern_cats = QUIZ_CONCERN_MAP.get(
        answers.get('concern', 'general'), QUIZ_CONCERN_MAP['general'])
    goal_cats = QUIZ_GOAL_CATS.get(answers.get('goal', ''), [])
    cap = BUDGET_LIMITS.get(answers.get('budget', 'any'))

    ranked = []
    for p in products:
        pts = 0.0
        reasons = []
        product_concerns = set(_as_list(p.concerns))
        if any(c in product_concerns for c in weights):
            pts += sum(w for c, w in weights.items() if c in product_concerns)
            reasons.append('Matches your main concern')
        skin_types = _as_list(p.skin_types)
        if skin in skin_types or 'all' in skin_types:
            pts += 1.5
            reasons.append('Suits your skin type')
        if sensitive and p.suitable_for_sensitive_skin:
            pts += 1.5
            reasons.append('Gentle for sensitive skin')
        if p.category in concern_cats or p.category in goal_cats:
            pts += 1.5
            reasons.append('Targets your goal')
        if cap and p.price and p.price > cap:
            pts -= 2.0
        score = max(0, min(100, round(pts * 10)))
        if score > 0:
            ranked.append({'product': p, 'score': score,
                           'reasons': reasons})
    ranked.sort(key=lambda r: r['score'], reverse=True)
    return ranked
