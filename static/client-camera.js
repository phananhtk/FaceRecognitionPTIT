// Only frames explicitly captured by this browser are sent to the training endpoint.
function clientCamera() {
  const video = $('#client-video'), status = $('#camera-status'), toggle = $('#camera-toggle');
  const one = $('#btn-one'), auto = $('#btn-auto'), stop = $('#btn-stop'), file = $('#camera-file');
  let epoch = 0, running = false, busy = false, opening = false, timer;
  const ready = () => video.srcObject?.getVideoTracks()[0]?.readyState === 'live' && video.readyState >= 2;
  function controls() {
    one.disabled = auto.disabled = !ready() || running || busy;
    file.disabled = running || busy;
    stop.hidden = !running;
    stop.style.display = running ? 'inline-flex' : 'none';
    auto.style.display = running ? 'none' : 'inline-flex';
    toggle.textContent = opening || video.srcObject ? 'Tắt camera' : 'Bật camera máy này';
  }
  function stopAuto() {
    clearTimeout(timer);
    running = false;
    epoch++;
    $('#bar').style.width = '0';
    controls();
  }
  function close(message = 'Camera đã tắt.') {
    stopAuto();
    opening = false;
    video.srcObject?.getTracks().forEach(track => track.stop());
    video.srcObject = null;
    status.textContent = message;
    controls();
  }
  async function open() {
    close();
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      status.textContent = 'Cần HTTPS để bật webcam. Bạn cũng có thể chọn ảnh trên thiết bị.';
      return;
    }
    const token = epoch;
    opening = true;
    controls();
    status.textContent = 'Hãy cho phép trình duyệt dùng camera của máy này.';
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: {ideal: 1280}, height: {ideal: 720} }, audio: false
      });
      if (token !== epoch) { stream.getTracks().forEach(t => t.stop()); return; }
      video.srcObject = stream;
      stream.getVideoTracks()[0].onended = () => {
        if (video.srcObject === stream) close('Camera đã ngắt. Bấm bật để thử lại.');
      };
      await video.play();
      if (token !== epoch) return;
      opening = false;
      status.textContent = 'Camera máy này • Chỉ để một người trong khung hình.';
      controls();
    } catch (e) {
      if (token === epoch) close(e.name === 'NotAllowedError'
        ? 'Chưa có quyền camera. Cho phép camera trong cài đặt trang rồi thử lại.'
        : 'Không mở được camera. Kiểm tra thiết bị hoặc chọn ảnh bên dưới.');
    }
  }
  async function capture(source, token) {
    if (busy || !current || token !== epoch) return false;
    const employee = current;
    busy = true;
    controls();
    try {
      const w = source.videoWidth || source.width, h = source.videoHeight || source.height;
      if (!w || !h) throw Error('Camera chưa sẵn sàng.');
      const scale = Math.min(1, 1280 / Math.max(w, h));
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(w * scale);
      canvas.height = Math.round(h * scale);
      canvas.getContext('2d').drawImage(source, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.92));
      if (!blob) throw Error('Không đọc được ảnh.');
      if (token !== epoch) return false;
      const res = await fetch('/api/employees/' + employee.id + '/capture', {
        method: 'POST', headers: {'Content-Type':'image/jpeg'}, body:blob
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        if (res.status !== 422 && token === epoch) stopAuto();
        throw Error(data.error || 'Không lưu được ảnh. Kiểm tra đăng nhập.');
      }
      employee.photos = data.photos;
      if (employee === current) updateCount();
      renderList();
      if (token === epoch) status.textContent = 'Đã lưu ảnh cho ' + employee.full_name;
      return true;
    } catch (e) {
      if (current === employee) status.textContent = e.message;
      return false;
    } finally {
      busy = false;
      controls();
    }
  }
  toggle.onclick = () => opening || video.srcObject ? close() : open();
  video.onplaying = controls;
  one.onclick = () => capture(video, epoch);
  stop.onclick = stopAuto;
  auto.onclick = () => {
    const token = epoch;
    let n = 0, attempts = 0;
    running = true;
    controls();
    async function step() {
      if (token !== epoch) return;
      if (!ready()) return close('Camera đã ngắt.');
      if (await capture(video, token)) n++;
      if (token !== epoch) return;
      $('#bar').style.width = (100 * n / AUTO_TARGET) + '%';
      if (n >= AUTO_TARGET || ++attempts >= 60) {
        stopAuto();
        status.textContent = 'Đã lưu ' + n + ' ảnh trong lượt chụp này.';
      } else timer = setTimeout(step, 700);
    }
    step();
  };
  file.onchange = async () => {
    const image = file.files[0], token = epoch;
    file.value = '';
    if (!image) return;
    try {
      const bitmap = await createImageBitmap(image);
      try { await capture(bitmap, token); } finally { bitmap.close(); }
    } catch { if (epoch === token) status.textContent = 'Vui lòng chọn ảnh JPEG hoặc PNG.'; }
  };
  document.addEventListener('visibilitychange', () => { if (document.hidden) close(); });
  window.addEventListener('pagehide', () => close());
  return {start: open, stop: close};
}
