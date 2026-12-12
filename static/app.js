// Tiện ích dùng chung cho mọi trang
const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const today = () => new Date().toLocaleDateString('sv');  // YYYY-MM-DD theo giờ máy
const initials = (name) => (String(name || '?').trim().split(/\s+/).pop()[0] || '?').toUpperCase();

// Gọi API JSON; lỗi thì hiện thông báo và ném lỗi
async function api(url, opts = {}) {
  if (opts.body && typeof opts.body !== 'string') {
    opts.body = JSON.stringify(opts.body);
    opts.headers = { 'Content-Type': 'application/json' };
  }
  const res = await fetch(url, opts);
  const data = (res.headers.get('content-type') || '').includes('json') ? await res.json() : null;
  if (!res.ok) {
    const msg = (data && data.error) || `Lỗi ${res.status}`;
    toast(msg, 'err');
    throw new Error(msg);
  }
  return data;
}

function toast(msg, type = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  $('#toasts').appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

// Hộp thoại: modal({title, body (HTML), okText, onOk(el) -> false để giữ mở, wide})
function modal({ title, body, okText = 'Lưu', onOk, wide = false }) {
  const bg = document.createElement('div');
  bg.className = 'modal-bg';
  bg.innerHTML = `<div class="modal card ${wide ? 'wide' : ''}"><h2>${esc(title)}</h2><div class="stack">${body}</div>
    <div class="modal-actions"><button class="btn btn-outline" data-close>Đóng</button>
    ${onOk ? `<button class="btn btn-primary" data-ok>${esc(okText)}</button>` : ''}</div></div>`;
  const close = () => bg.remove();
  bg.addEventListener('click', (e) => { if (e.target === bg || e.target.hasAttribute('data-close')) close(); });
  if (onOk) {
    $('[data-ok]', bg).addEventListener('click', async (e) => {
      e.target.disabled = true;
      try { if ((await onOk(bg)) !== false) close(); } catch (_) { /* đã báo lỗi */ }
      e.target.disabled = false;
    });
  }
  document.body.appendChild(bg);
  return bg;
}

// Menu chuột phải: contextMenu(event, [{label, action}])
function contextMenu(ev, items) {
  ev.preventDefault();
  document.querySelectorAll('.ctx-menu').forEach((m) => m.remove());
  const menu = document.createElement('div');
  menu.className = 'ctx-menu card';
  items.forEach(({ label, action }) => {
    const it = document.createElement('div');
    it.textContent = label;
    it.onclick = () => { menu.remove(); action(); };
    menu.appendChild(it);
  });
  menu.style.left = `${Math.min(ev.clientX, innerWidth - 200)}px`;
  menu.style.top = `${Math.min(ev.clientY, innerHeight - 100)}px`;
  document.body.appendChild(menu);
  setTimeout(() => document.addEventListener('click', () => menu.remove(), { once: true }));
}

function requireLogin() {
  if (window.IS_ADMIN) return true;
  toast('Vui lòng đăng nhập để chỉnh sửa', 'info');
  return false;
}

// Đồng hồ trên thanh tiêu đề
setInterval(function tick() {
  const now = new Date(), t = $('#clock-time'), d = $('#clock-date');
  if (t) t.textContent = now.toLocaleTimeString('vi-VN', { hour12: false });
  if (d) d.textContent = now.toLocaleDateString('vi-VN', { weekday: 'long', day: '2-digit', month: '2-digit', year: 'numeric' });
  return tick;
}(), 1000);
