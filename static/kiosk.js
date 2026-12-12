// Trang Camera chấm công: khung camera dùng chung (facecam.js) + lượt chấm gần đây + lời chào + toàn màn hình.
(() => {
  const RECENT_MS = 1000;   // danh sách lượt gần đây làm mới mỗi giây
  const TEXT = {
    voice_on: '🔊 Đang bật lời chào', voice_off: '🔈 Bật lời chào',
    full_on: '⛶ Thoát toàn màn hình', full_off: '⛶ Toàn màn hình',
    greet: (name) => `Xin chào ${name}`,
    no_recent: 'Chưa có lượt nào.',
  };
  const btnVoice = $('#btn-voice'), btnFull = $('#btn-full');
  let voice = false, recentTimer = 0, recentKey = '', recentBusy = false;

  function speak(text) {
    if (!('speechSynthesis' in window)) return;
    const u = new SpeechSynthesisUtterance(text);
    u.lang = 'vi-VN';
    speechSynthesis.speak(u);
  }

  // ── Lượt chấm công gần đây: hỏi mỗi giây, chỉ vẽ lại khi có thay đổi (ảnh không tải lại / nhấp nháy) ──
  async function loadRecent() {
    if (recentBusy) return;
    recentBusy = true;
    try {
      const res = await fetch('/api/recent', { cache: 'no-store' });
      if (!res.ok) return;
      const d = await res.json(), key = JSON.stringify(d);
      if (key === recentKey) return;
      recentKey = key;
      $('#present').textContent = d.present;
      $('#total').textContent = d.total;
      $('#recent').innerHTML = d.items.map((it) => {
        const avatar = it.url ? `<img class="avatar" src="${esc(it.url)}" alt="">`
          : `<div class="avatar">${esc(initials(it.full_name))}</div>`;
        const day = it.date !== today() ? ' · ' + esc(it.date.split('-').reverse().join('/')) : '';
        return `<div class="recent-item">${avatar}
          <div><b>${esc(it.full_name)}</b><span class="muted">${esc(it.time)}${day}</span></div></div>`;
      }).join('') || `<div class="muted">${TEXT.no_recent}</div>`;
    } catch (_) { /* mất kết nối tạm thời: thử lại ở lần sau */ } finally {
      recentBusy = false;
    }
  }

  function startRecent() {
    clearInterval(recentTimer);
    loadRecent();
    recentTimer = setInterval(loadRecent, RECENT_MS);
  }

  FaceCam($('[data-facecam]'), {
    fillLight: true,
    onCheckin: (c) => { if (voice) speak(TEXT.greet(c.name)); loadRecent(); },
  });

  btnVoice.addEventListener('click', () => {
    voice = !voice;
    btnVoice.textContent = voice ? TEXT.voice_on : TEXT.voice_off;
    btnVoice.setAttribute('aria-pressed', String(voice));
    if (voice) speak('Đã bật lời chào');
  });

  // Toàn màn hình: ẩn thanh menu (CSS theo lớp is-fullscreen trên <body>)
  if (document.fullscreenEnabled) {
    btnFull.hidden = false;
    btnFull.addEventListener('click', () => (document.fullscreenElement
      ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {}));
    document.addEventListener('fullscreenchange', () => {
      const on = Boolean(document.fullscreenElement);
      document.body.classList.toggle('is-fullscreen', on);
      btnFull.textContent = on ? TEXT.full_on : TEXT.full_off;
    });
  }

  document.addEventListener('visibilitychange', () => (document.hidden ? clearInterval(recentTimer) : startRecent()));
  window.addEventListener('pagehide', () => clearInterval(recentTimer));
  startRecent();
})();
