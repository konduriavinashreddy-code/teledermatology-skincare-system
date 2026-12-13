// Shared product card renderer + SVG product illustrations (ported from the React app).
const PRODUCT_ART = {
  cleanser:      { colors: ['#b9d9c1', '#edf5e8'], shape: 'bottle' },
  'face wash':   { colors: ['#a9cdbb', '#e5f1e8'], shape: 'tube' },
  moisturizer:   { colors: ['#a9c2df', '#edf3fb'], shape: 'jar' },
  sunscreen:     { colors: ['#e8b58d', '#fff1dd'], shape: 'tube' },
  serum:         { colors: ['#bea1d6', '#f4eaf8'], shape: 'dropper' },
  'acne care':   { colors: ['#d69e90', '#faeae4'], shape: 'bottle' },
  toner:         { colors: ['#9cbfbe', '#e8f3f0'], shape: 'bottle' },
  'dark spot care': { colors: ['#d4ad68', '#fbf0d9'], shape: 'dropper' },
  'eye care':    { colors: ['#c5b98a', '#f6f0dc'], shape: 'tube' },
  'lip care':    { colors: ['#cf96a9', '#f8e8ee'], shape: 'jar' },
  'body care':   { colors: ['#a7be91', '#ebf2df'], shape: 'bottle' },
};

let _artSeq = 0;

function productArtSVG(product, className) {
  const art = PRODUCT_ART[(product.category || '').toLowerCase()]
    || { colors: ['#9eb9a0', '#eef3e8'], shape: 'bottle' };
  const [c1, c2] = art.colors;
  const id = 'pa' + (++_artSeq);
  const title = (product.name || '').replace(/\s*\(Demo\)/i, '');
  const short = title.length > 19 ? title.slice(0, 17) + '…' : title;

  let shape = '';
  if (art.shape === 'bottle') {
    shape = `<rect x="158" y="46" width="44" height="22" rx="5" fill="${c1}"/>
      <rect x="151" y="65" width="58" height="17" rx="4" fill="${c2}" stroke="#fff" stroke-opacity=".8"/>
      <rect x="131" y="78" width="98" height="119" rx="20" fill="url(#pack-${id})" stroke="#fff" stroke-width="2"/>`;
  } else if (art.shape === 'tube') {
    shape = `<path d="M145 58 Q180 47 215 58 L207 185 Q180 199 153 185 Z" fill="url(#pack-${id})" stroke="#fff" stroke-width="2"/>
      <path d="M145 58 Q180 48 215 58 L213 76 Q180 84 147 76 Z" fill="${c1}" opacity=".8"/>
      <rect x="165" y="184" width="30" height="13" rx="4" fill="${c1}"/>`;
  } else if (art.shape === 'jar') {
    shape = `<rect x="137" y="91" width="86" height="16" rx="5" fill="${c1}"/>
      <rect x="132" y="105" width="96" height="81" rx="17" fill="url(#pack-${id})" stroke="#fff" stroke-width="2"/>
      <path d="M136 120 Q180 128 224 120" fill="none" stroke="${c1}" stroke-opacity=".45" stroke-width="2"/>`;
  } else {
    shape = `<rect x="169" y="47" width="22" height="28" rx="5" fill="${c1}"/>
      <rect x="173" y="30" width="14" height="22" rx="7" fill="${c1}"/>
      <rect x="151" y="72" width="58" height="15" rx="4" fill="${c2}" stroke="#fff"/>
      <rect x="137" y="84" width="86" height="110" rx="17" fill="url(#pack-${id})" stroke="#fff" stroke-width="2"/>`;
  }

  const labelY = art.shape === 'jar' ? 128 : 112;
  return `<svg class="${className || ''}" viewBox="0 0 360 240" role="img" aria-label="Illustration of ${product.name}">
    <defs>
      <linearGradient id="bg-${id}" x1="0" y1="0" x2="1" y2="1">
        <stop stop-color="${c1}" stop-opacity=".24"/><stop offset="1" stop-color="${c2}"/>
      </linearGradient>
      <linearGradient id="pack-${id}" x1="0" y1="0" x2="1" y2="1">
        <stop stop-color="#fff"/><stop offset="1" stop-color="${c2}"/>
      </linearGradient>
    </defs>
    <rect width="360" height="240" fill="url(#bg-${id})"/>
    <circle cx="285" cy="45" r="80" fill="${c1}" opacity=".16"/>
    <circle cx="65" cy="213" r="95" fill="${c1}" opacity=".12"/>
    <ellipse cx="180" cy="205" rx="79" ry="11" fill="#46574a" opacity=".12"/>
    ${shape}
    <rect x="144" y="${labelY}" width="72" height="49" rx="6" fill="#fff" fill-opacity=".76"/>
    <path d="M158 126h44" stroke="${c1}" stroke-width="3" stroke-linecap="round"/>
    <text x="180" y="144" text-anchor="middle" fill="#354a3a" font-size="7" font-weight="700" letter-spacing="1.2">DERMACARE</text>
    <text x="180" y="157" text-anchor="middle" fill="#657669" font-size="6">${short}</text>
    <text x="180" y="168" text-anchor="middle" fill="#87958a" font-size="5" letter-spacing="1">SKIN CARE</text>
    <text x="180" y="226" text-anchor="middle" fill="#65776a" font-size="8" font-weight="700" letter-spacing="1.4">ILLUSTRATIVE DEMO PRODUCT</text>
  </svg>`;
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function productCardHTML(p, { featured = false } = {}) {
  const badges = [
    p.fragrance_free ? 'Fragrance-free' : null,
    p.vegan ? 'Vegan' : null,
    p.cruelty_free ? 'Cruelty-free' : null,
  ].filter(Boolean).map(b => `<span>${b}</span>`).join('');
  const reasons = (p.reasons || []).slice(0, 2)
    .map(r => `<span class="reason">✓ ${esc(r)}</span>`).join('');
  const score = p.match_score != null
    ? `<div class="match-row"><span>Match</span><div class="match-track"><i style="width:${Math.max(4, Math.min(100, p.match_score))}%"></i></div><b>${p.match_score}%</b></div>`
    : '';
  const rating = p.rating != null ? p.rating.toFixed(1) : '4.6';
  const savedCls = p.saved ? 'save-button saved' : 'save-button';
  const heart = p.saved ? '♥' : '♡';

  return `<article class="product-card${featured ? ' product-card-featured' : ''}">
    <div class="product-art">
      ${p.image_url
        ? `<img class="product-image" src="${esc(p.image_url)}" alt="${esc(p.name)}" loading="lazy"/>`
        : productArtSVG(p, 'product-image')}
      <div class="product-art-top">
        <span class="category-chip">${esc(p.category)}</span>
        <button class="${savedCls}" data-save="${p.id}" aria-label="Save product">${heart}</button>
      </div>
      <small>DEMO CATALOG</small>
    </div>
    <div class="product-card-body">
      <div class="product-brand"><span>${esc(p.brand)}</span><span class="rating-pill">★ ${rating}</span></div>
      <h3>${esc(p.name)}</h3>
      <p>${esc(p.description)}</p>
      <div class="product-meta"><b>${esc(p.currency || '₹')}${p.price}</b></div>
      ${score}
      <div class="product-badges">${badges}</div>
      ${reasons}
      <div class="marketplace-links">
        <a href="${esc(p.amazon_url)}" target="_blank" rel="noreferrer">Amazon ↗</a>
        <a href="${esc(p.flipkart_url)}" target="_blank" rel="noreferrer">Flipkart ↗</a>
      </div>
      <small class="catalog-note">Demo concept only · marketplace search, not a verified listing</small>
    </div>
  </article>`;
}

// Wire save buttons (delegated). Requires window.__savedToggle handler or fetch inline.
document.addEventListener('click', async e => {
  const btn = e.target.closest('[data-save]');
  if (!btn) return;
  const id = btn.dataset.save;
  const saved = btn.classList.contains('saved');
  try {
    await fetch(`/api/products/${id}/save`, { method: saved ? 'DELETE' : 'POST' });
    btn.classList.toggle('saved', !saved);
    btn.textContent = saved ? '♡' : '♥';
    if (window.onProductSaveToggle) window.onProductSaveToggle(id, !saved);
  } catch (_) { /* ignore */ }
});
