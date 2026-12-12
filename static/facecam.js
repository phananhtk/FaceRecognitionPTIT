// Khung camera dùng chung: trang Camera chấm công và Nhân viên & Train (markup: templates/_facecam.html).
// * Hình: luồng MJPEG sạch /video_feed?overlay=0 (server đã lật gương nếu CAMERA_MIRROR, tăng sáng nếu phòng tối).
// * Dữ liệu: /api/live — kết quả nhận diện mới nhất: hộp mặt + 5 điểm mốc SCRFD (2 mắt, mũi, 2 khoé miệng),
//   toạ độ 0–1 theo chính khung hình đang hiển thị, kèm trạng thái (chưa thấy mặt, quá nhỏ, đang xác minh...).
// * 2 lớp tách riêng: khung căn cố định (.guide, theo vùng nhận diện của server) và lớp điểm mốc bám mặt (canvas).
// * Vòng hỏi /api/live (không gửi trùng khi đang chờ) tách khỏi vòng vẽ requestAnimationFrame (nội suy cho mượt).
// Dùng: const cam = FaceCam(rootEl, { text, onCheckin, autoStart, fillLight }); cam.start(); cam.stop();
window.FaceCam = function FaceCam(root, opts = {}) {
  const TEXT = Object.assign({   // ứng dụng chỉ có tiếng Việt: gom chuỗi hiển thị về một chỗ
    starting: 'Đang mở camera…',
    paused: 'Camera đang tạm dừng.',
    busy: 'Hệ thống đang bận, vui lòng chờ…',
    no_face: 'Đưa khuôn mặt vào giữa khung.',
    off_center: 'Đưa khuôn mặt vào giữa khung.',
    too_small: 'Tiến gần hơn.',
    multiple: 'Vui lòng chỉ để một người trong khung.',
    verifying: 'Đang xác minh…',
    unsure: 'Chưa chắc chắn — nhìn thẳng vào camera và giữ yên.',
    stranger: 'Không nhận ra khuôn mặt.',
    stranger_sub: 'Nhân viên mới vui lòng liên hệ quản trị để đăng ký khuôn mặt.',
    camera_error: 'Không mở được camera.',
    camera_lost: 'Mất tín hiệu camera.',
    camera_lost_sub: 'Hệ thống đang tự kết nối lại camera.',
    stream_error: 'Không tải được hình camera.',
    service_down: 'Service nhận dạng chưa chạy.',
    retrying: 'Đang thử kết nối lại…',
    checked_in: (name) => `Chấm công thành công · ${name}`,
    recognized: (name) => `Đã xác minh · ${name}`,
    at: (time) => `Lúc ${time}`,
    logged_at: (time) => `Đã chấm công lúc ${time}`,
  }, opts.text || {});
  // tone quyết định màu khung + biểu tượng: wait (đang chờ), idle (hướng dẫn), scan (đang xác minh),
  // warn, error, ok (đã xác minh)
  const TONE = {
    starting: 'wait', paused: 'wait', busy: 'wait', no_face: 'idle', off_center: 'idle', too_small: 'idle',
    multiple: 'warn', verifying: 'scan', unsure: 'warn', stranger: 'error', camera_error: 'error',
    camera_lost: 'error', stream_error: 'error', service_down: 'error', recognized: 'ok', checked_in: 'ok',
  };
  const RETRY = new Set(['camera_error', 'camera_lost', 'stream_error', 'service_down']);
  const FACE_COLOR = { verifying: '#22d3ee', recognized: '#22c55e', unsure: '#f59e0b', stranger: '#fb7185' };
  const LINKS = [[0, 1], [3, 4], [0, 2], [1, 2], [2, 3], [2, 4]];   // nối mắt–mắt, miệng–miệng, mắt→mũi→khoé miệng
  const POLL_MS = 200, POLL_DOWN_MS = 2000, LIVE_STALE_MS = 2500, HOLD_MS = 4000;
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');

  const q = (sel) => root.querySelector(sel);
  const view = q('.viewport'), img = q('.fc-img'), guide = q('.guide'), lightChip = q('.fc-light');
  const canvas = q('.fc-landmarks'), ctx = canvas.getContext('2d');
  const statusEl = q('.status'), statusText = q('.status-text'), statusSub = q('.status-sub'), stepsEl = q('.steps');
  const btnRetry = q('.fc-retry');

  let wanted = false, running = false, inflight = false, fails = 0, streamErr = false;
  let live = null, liveAt = 0, lastCheckins = null, hold = null;
  let pollTimer = 0, retryTimer = 0, raf = 0;
  let targets = [], shown = [];   // điểm mốc mới nhất / đang vẽ (nội suy dần về targets)
  let roiKey = '', natKey = '', renderKey = '', prevT = 0, cleared = true;

  // ── Quy đổi toạ độ: khung hình gốc (fw×fh, chuẩn hoá 0–1) -> pixel CSS trong .viewport ───────────────
  // Tính cả object-fit (cover cắt bớt 2 bên trên điện thoại, contain thì có viền). Lật gương đã làm ở server
  // cho cả hình lẫn toạ độ, nên ở đây không lật lại.
  function frameSize() {
    if (img.naturalWidth) return [img.naturalWidth, img.naturalHeight];
    return live && live.frame ? live.frame : null;
  }

  function mapper() {
    const fs = frameSize(), cw = view.clientWidth, ch = view.clientHeight;
    if (!fs || !cw || !ch) return null;
    const [fw, fh] = fs;
    const s = getComputedStyle(img).objectFit === 'contain' ? Math.min(cw / fw, ch / fh) : Math.max(cw / fw, ch / fh);
    const ox = (cw - fw * s) / 2, oy = (ch - fh * s) / 2;
    return { x: (nx) => ox + nx * fw * s, y: (ny) => oy + ny * fh * s, cw, ch };
  }

  function defaultRoi([fw, fh]) {   // giống face.roi(): hình vuông 80% cạnh ngắn, ở giữa
    const side = Math.floor(Math.min(fw, fh) * 0.8);
    return [Math.floor((fw - side) / 2) / fw, Math.floor((fh - side) / 2) / fh, side / fw, side / fh];
  }

  function layout() {
    const fs = frameSize();
    if (fs) {
      view.style.setProperty('--frame-ar', `${fs[0]} / ${fs[1]}`);
      view.style.setProperty('--frame-r', String(fs[0] / fs[1]));
    }
    const m = mapper();
    if (!m) return;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(m.cw * dpr), h = Math.round(m.ch * dpr);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; cleared = false; }
    const [rx, ry, rw, rh] = (live && live.roi) || defaultRoi(fs);
    Object.assign(guide.style, {
      left: `${m.x(rx)}px`, top: `${m.y(ry)}px`,
      width: `${m.x(rx + rw) - m.x(rx)}px`, height: `${m.y(ry + rh) - m.y(ry)}px`,
    });
    guide.hidden = false;
  }

  // ── Trạng thái hiển thị ─────────────────────────────────────────────────────────────────────────────
  function mainFace() {
    const faces = (live && live.faces) || [];
    return faces.find((f) => f.status === 'recognized') || faces[0] || null;
  }

  function currentState() {
    if (!wanted) return 'paused';
    if (hold) return 'checked_in';
    if (fails >= 2) return 'service_down';
    if (streamErr) return 'stream_error';
    if (!live || !img.naturalWidth) return live && RETRY.has(live.state) ? live.state : 'starting';
    return live.state;
  }

  function render() {
    const state = currentState(), face = mainFace();
    let text = TEXT[state], sub = '', steps = '';
    if (state === 'checked_in') { text = TEXT.checked_in(hold.name); sub = TEXT.at(hold.time); }
    else if (state === 'recognized' && face) {
      text = TEXT.recognized(face.name || '');
      sub = face.logged_at ? TEXT.logged_at(face.logged_at) : '';
    } else if (state === 'verifying' && face) {
      const need = live.confirm_needed || 3, got = Math.min(face.votes || 0, need);
      steps = Array.from({ length: need }, (_, i) => `<i class="${i < got ? 'on' : ''}"></i>`).join('');
    } else if (state === 'stranger') sub = TEXT.stranger_sub;
    else if (state === 'camera_error') sub = (live && live.camera_error) || '';
    else if (state === 'camera_lost') sub = TEXT.camera_lost_sub;
    else if (state === 'service_down' || state === 'stream_error') sub = TEXT.retrying;
    const dim = Boolean(wanted && live && live.brightened && img.naturalWidth);

    const key = [state, text, sub, steps, dim].join('|');
    if (key === renderKey) return;
    renderKey = key;
    const tone = TONE[state] || 'idle';
    view.dataset.tone = tone;
    statusEl.dataset.tone = tone;
    statusText.textContent = text;
    statusSub.textContent = sub;
    statusSub.hidden = !sub;
    stepsEl.innerHTML = steps;
    stepsEl.hidden = !steps;
    btnRetry.hidden = !RETRY.has(state);
    lightChip.hidden = !dim;
    if (opts.fillLight) document.body.classList.toggle('fill-light', dim);   // nền trắng hơn để chiếu sáng mặt
  }

  // ── Dữ liệu nhận diện ───────────────────────────────────────────────────────────────────────────────
  const clone = (f) => ({
    box: f.box.slice(), points: f.points.map((p) => p.slice()), status: f.status, name: f.name || '',
  });

  function setTargets(faces) {
    targets = faces.map(clone);
    if (reduceMotion.matches || targets.length !== shown.length) shown = targets.map(clone);   // số mặt đổi: nhảy thẳng
    else shown.forEach((s, i) => { s.status = targets[i].status; s.name = targets[i].name; });
  }

  function celebrate(c) {
    hold = { name: c.name, time: String(c.time).slice(11, 19), until: performance.now() + HOLD_MS };
    render();
    if (opts.onCheckin) opts.onCheckin(c);
  }

  function onLive(d) {
    live = d; liveAt = performance.now(); fails = 0;
    if (lastCheckins === null || d.checkins < lastCheckins) lastCheckins = d.checkins;   // lần đầu / service chạy lại
    else if (d.checkins > lastCheckins) {
      lastCheckins = d.checkins;
      if (d.last_checkin) celebrate(d.last_checkin);
    }
    setTargets(d.faces || []);
    const key = JSON.stringify([d.frame, d.roi]);
    if (key !== roiKey) { roiKey = key; layout(); }
    render();
  }

  function onLiveError() {
    fails += 1;
    if (fails >= 2) { live = null; setTargets([]); }
    render();
  }

  async function pollLive() {
    if (!running || inflight) return;
    inflight = true;
    const ctrl = new AbortController(), timer = setTimeout(() => ctrl.abort(), 2500);
    try {
      const res = await fetch('/api/live', { signal: ctrl.signal, cache: 'no-store' });
      const data = await res.json().catch(() => null);
      if (!running) return;   // đã rời trang / ẩn tab / tạm dừng trong lúc chờ: bỏ kết quả muộn
      if (!res.ok || !data) throw new Error((data && data.error) || `HTTP ${res.status}`);
      onLive(data);
    } catch (_) {
      if (running) onLiveError();
    } finally {
      clearTimeout(timer);
      inflight = false;
      if (running) pollTimer = setTimeout(pollLive, fails >= 2 ? POLL_DOWN_MS : POLL_MS);   // service tắt: hỏi thưa lại
    }
  }

  // ── Lớp điểm mốc (canvas) ───────────────────────────────────────────────────────────────────────────
  function lerp(a, b, k) { for (let i = 0; i < a.length; i++) a[i] += (b[i] - a[i]) * k; }

  function brackets(x1, y1, x2, y2, color) {
    const l = Math.min(x2 - x1, y2 - y1) * 0.2;
    ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.globalAlpha = 0.9;
    ctx.beginPath();
    [[x1, y1, 1, 1], [x2, y1, -1, 1], [x1, y2, 1, -1], [x2, y2, -1, -1]].forEach(([x, y, dx, dy]) => {
      ctx.moveTo(x + dx * l, y); ctx.lineTo(x, y); ctx.lineTo(x, y + dy * l);
    });
    ctx.stroke();
  }

  function label(text, cx, y, color, maxW) {
    ctx.font = '600 14px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    const w = Math.min(ctx.measureText(text).width + 20, maxW - 8), h = 26;
    const x = Math.max(4, Math.min(cx - w / 2, maxW - w - 4)), top = Math.max(4, y - h);
    ctx.globalAlpha = 1; ctx.fillStyle = 'rgba(255, 255, 255, .92)'; ctx.strokeStyle = color; ctx.lineWidth = 1.5;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, top, w, h, 13); else ctx.rect(x, top, w, h);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#0f172a'; ctx.textBaseline = 'middle'; ctx.textAlign = 'center';
    ctx.fillText(text, x + w / 2, top + h / 2, w - 16);
  }

  function draw() {
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const m = mapper();
    if (!m || !shown.length || !img.naturalWidth) return;   // chưa có hình thì không vẽ điểm mốc lơ lửng
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    for (const f of shown) {
      const color = FACE_COLOR[f.status] || FACE_COLOR.verifying;
      const x1 = m.x(f.box[0]), y1 = m.y(f.box[1]), x2 = m.x(f.box[2]), y2 = m.y(f.box[3]);
      brackets(x1, y1, x2, y2, color);
      const p = f.points.map(([x, y]) => [m.x(x), m.y(y)]);   // 0,1 mắt · 2 mũi · 3,4 khoé miệng
      if (p.length === 5) {
        ctx.globalAlpha = 0.5; ctx.lineWidth = 1; ctx.strokeStyle = color;
        ctx.beginPath();
        LINKS.forEach(([a, b]) => { ctx.moveTo(...p[a]); ctx.lineTo(...p[b]); });
        ctx.stroke();
      }
      ctx.globalAlpha = 1; ctx.fillStyle = color; ctx.shadowColor = color; ctx.shadowBlur = 10;
      p.forEach(([x, y]) => { ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fill(); });
      ctx.shadowBlur = 0;
      if (f.status === 'recognized' && f.name) label(f.name, (x1 + x2) / 2, y1 - 8, color, m.cw);
    }
    ctx.globalAlpha = 1;
  }

  function frame(t) {
    raf = requestAnimationFrame(frame);
    const nat = `${img.naturalWidth}x${img.naturalHeight}`;
    if (nat !== natKey) { natKey = nat; layout(); render(); }   // khung hình đầu tiên / đổi độ phân giải
    if (hold && performance.now() > hold.until) { hold = null; render(); }
    if (shown.length && performance.now() - liveAt > LIVE_STALE_MS) { targets = []; shown = []; }   // mất dấu
    const dt = prevT ? t - prevT : 16;
    prevT = t;
    const k = reduceMotion.matches ? 1 : 1 - Math.exp(-dt / 90);
    shown.forEach((s, i) => {
      const g = targets[i];
      if (!g) return;
      lerp(s.box, g.box, k);
      s.points.forEach((pt, j) => g.points[j] && lerp(pt, g.points[j], k));
    });
    if (shown.length) { draw(); cleared = false; } else if (!cleared) { draw(); cleared = true; }
  }

  // ── Luồng video ─────────────────────────────────────────────────────────────────────────────────────
  function connectStream() {
    clearTimeout(retryTimer);
    streamErr = false;
    img.src = `/video_feed?overlay=0&t=${Date.now()}`;
  }

  img.addEventListener('error', () => {
    if (!running || !img.getAttribute('src')) return;
    streamErr = true;
    render();
    clearTimeout(retryTimer);
    retryTimer = setTimeout(connectStream, 3000);   // service khởi động lại / chưa chạy: tự thử lại
  });

  btnRetry.addEventListener('click', () => {
    fails = 0;
    connectStream();
    render();
    if (!inflight) { clearTimeout(pollTimer); pollLive(); }
  });

  // ── Vòng đời: chạy khi được yêu cầu và tab đang hiện; dừng luồng hình, hẹn giờ, vòng vẽ khi ẩn / rời trang ─
  function resume() {
    if (running || !wanted || document.hidden) return;
    running = true;
    connectStream();
    pollLive();
    prevT = 0;
    raf = requestAnimationFrame(frame);
  }

  function pause() {
    running = false;
    clearTimeout(pollTimer); clearTimeout(retryTimer); cancelAnimationFrame(raf);
    img.removeAttribute('src');          // đóng kết nối MJPEG
    natKey = ''; hold = null; lastCheckins = null;   // chạy lại: lấy mốc mới, không báo lượt cũ
    targets = []; shown = [];
    draw();
    if (opts.fillLight) document.body.classList.remove('fill-light');
  }

  new ResizeObserver(() => { layout(); cleared = false; }).observe(view);   // đổi kích thước / xoay / hiện panel
  reduceMotion.addEventListener('change', () => { shown = targets.map(clone); });
  document.addEventListener('visibilitychange', () => (document.hidden ? pause() : resume()));
  window.addEventListener('pagehide', pause);
  window.addEventListener('pageshow', (e) => { if (e.persisted) resume(); });

  const api = {
    start() { wanted = true; resume(); render(); },
    stop() { wanted = false; pause(); render(); },
  };
  if (opts.autoStart !== false) api.start(); else render();
  return api;
};
