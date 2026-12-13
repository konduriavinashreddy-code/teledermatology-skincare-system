"""Download real skincare product photos from Wikimedia Commons.

Saves images to static/products/ and writes index.json (ordered filename
list) which catalog.py uses to assign photos to products.
"""
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'static', 'products')
TARGET = 150  # total images wanted in static/products/

QUERIES = [
    'skincare product', 'face cream', 'cosmetic cream', 'face moisturizer',
    'lotion bottle', 'body lotion', 'serum bottle cosmetic', 'facial serum',
    'sunscreen', 'sun cream', 'face wash', 'facial cleanser',
    'lip balm', 'lipstick cosmetic', 'shower gel', 'body wash',
    'facial toner', 'face mask cosmetic', 'eye cream', 'hand cream',
    'cosmetic bottle', 'skin care', 'moisturizer', 'face oil',
    'blemish cream', 'anti aging cream', 'night cream', 'day cream',
    'cosmetic tube', 'cream jar', 'skincare jar', 'facial oil',
    'micellar water', 'sheet mask', 'face scrub', 'beauty product',
    'cosmetics flatlay', 'skincare flatlay', 'spa products',
    'natural cosmetics', 'organic skincare', 'men skincare',
    'baby lotion', 'after shave', 'face mist', 'thermal water',
    'skincare essence', 'ampoule bottle', 'skin oil', 'face butter',
    'cleansing oil', 'makeup remover', 'hand sanitizer gel',
]

API = 'https://commons.wikimedia.org/w/api.php'
UA = {'User-Agent': 'DermaCareAI/1.0 (educational demo; contact: local)'}


def api_get(params):
    url = API + '?' + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


TITLES_FILE = os.path.join(OUT_DIR, 'titles.json')


def candidates(seen):
    for q in QUERIES:
        try:
            data = api_get({
                'action': 'query', 'generator': 'search',
                'gsrsearch': q + ' filetype:bitmap',
                'gsrnamespace': 6, 'gsrlimit': 20,
                'prop': 'imageinfo', 'iiprop': 'url|mime|size',
                'iiurlwidth': 480, 'format': 'json', 'formatversion': 2,
            })
        except Exception as e:
            print(f'  query failed ({q}): {e}')
            continue
        for page in (data.get('query') or {}).get('pages', []):
            info = (page.get('imageinfo') or [{}])[0]
            title = page.get('title', '')
            thumb = info.get('thumburl')
            mime = info.get('mime', '')
            size = info.get('size', 0)
            if not thumb or title in seen:
                continue
            if mime not in ('image/jpeg', 'image/png') or size < 20000:
                continue
            seen.add(title)
            yield title, thumb, mime
        time.sleep(0.3)


def looks_valid(path, mime):
    with open(path, 'rb') as f:
        head = f.read(12)
    if mime == 'image/png':
        return head.startswith(b'\x89PNG')
    return head.startswith(b'\xff\xd8')


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    existing = sorted(f for f in os.listdir(OUT_DIR)
                      if f.startswith('prod_')
                      and f.lower().endswith(('.jpg', '.png')))
    files = list(existing)
    n = len(existing)
    # titles of already-yielded images, so re-runs don't duplicate them
    try:
        with open(TITLES_FILE) as f:
            data = json.load(f)
        seen = set(data.values()) if isinstance(data, dict) else set(data)
    except (OSError, ValueError):
        seen = set()
    for title, url, mime in candidates(seen):
        if n >= TARGET:
            break
        ext = '.png' if mime == 'image/png' else '.jpg'
        fname = f'prod_{n + 1:03d}{ext}'
        path = os.path.join(OUT_DIR, fname)
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r, \
                    open(path, 'wb') as f:
                f.write(r.read())
            if not looks_valid(path, mime):
                os.remove(path)
                continue
            files.append(fname)
            n += 1
            if n % 10 == 0:
                print(f'  {n} images...')
        except Exception as e:
            print(f'  download failed ({title}): {e}')
        time.sleep(0.25)

    # drop exact-duplicate images (same bytes) keeping the first copy
    seen_hash = {}
    unique = []
    for fname in files:
        path = os.path.join(OUT_DIR, fname)
        try:
            with open(path, 'rb') as f:
                h = hashlib.md5(f.read()).hexdigest()
        except OSError:
            continue
        if h in seen_hash:
            os.remove(path)
            continue
        seen_hash[h] = fname
        unique.append(fname)
    files = unique

    with open(os.path.join(OUT_DIR, 'index.json'), 'w') as f:
        json.dump(files, f)
    with open(TITLES_FILE, 'w') as f:
        json.dump(sorted(seen), f)
    print(f'Done: {len(files)} images -> {OUT_DIR}')


if __name__ == '__main__':
    main()
