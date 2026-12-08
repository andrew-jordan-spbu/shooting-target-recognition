function showSource(type) {
  ['usb', 'ip', 'file'].forEach(t => {
    const el = document.getElementById('src-' + t);
    if (el) el.classList.toggle('hidden', t !== type);
  });
  const rtspInput = document.querySelector('input[name="rtsp_url"]');
  const fileInput = document.querySelector('input[name="video_file"]');
  if (rtspInput) rtspInput.required = (type === 'ip');
  if (fileInput) fileInput.required = (type === 'file');
}

// Start page: choosing a model moves the threshold slider to that model's default.
document.querySelectorAll('input[name="model"][data-conf]').forEach(el => {
  el.addEventListener('change', () => {
    const conf = document.getElementById('conf');
    if (!conf || !el.checked) return;
    conf.value = el.dataset.conf;
    conf.dispatchEvent(new Event('input'));
  });
});
