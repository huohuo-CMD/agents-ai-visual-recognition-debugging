const API_BASE = '';
const WS_URL = `ws://${window.location.host}/ws`;

let ws = null;
let reconnectTimer = null;
let currentPage = 'live';
let lastUpdateTime = Date.now();
let frameCount = 0;
let fpsInterval = null;

// Toast notification
function showToast(message, type = 'info') {
  const container = document.getElementById('toastContainer');
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(120%)';
    setTimeout(() => toast.remove(), 300);
  }, 3000);
}

// WebSocket
function connectWS() {
  if (ws && (ws.readyState === WebSocket.CONNECTING || ws.readyState === WebSocket.OPEN)) return;

  ws = new WebSocket(WS_URL);

  ws.onopen = () => {
    updateConnectionStatus(true);
    clearTimeout(reconnectTimer);
    requestStatus();
  };

  ws.onmessage = (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === 'status') {
      handleStatusUpdate(msg.data);
    } else if (msg.type === 'pong') {
      // heartbeat ack
    }
  };

  ws.onclose = () => {
    updateConnectionStatus(false);
    reconnectTimer = setTimeout(connectWS, 3000);
  };

  ws.onerror = (err) => {
    console.error('WebSocket error:', err);
    ws.close();
  };
}

function updateConnectionStatus(connected) {
  const pill = document.getElementById('connStatus');
  const text = document.getElementById('connText');
  if (connected) {
    pill.className = 'status-pill';
    text.textContent = '实时连接';
  } else {
    pill.className = 'status-pill warning';
    text.textContent = '已断开';
  }
}

function requestStatus() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: 'get_status' }));
  }
}

function sendPing() {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: 'ping' }));
  }
}

// Handle real-time status
function handleStatusUpdate(data) {
  lastUpdateTime = Date.now();

  // Alarm banner
  const banner = document.getElementById('alarmBanner');
  const alarmText = document.getElementById('alarmText');
  const confBar = document.getElementById('confidenceBar');

  banner.className = `alarm-banner ${data.alarm_level}`;
  alarmText.textContent = `${data.alarm_label} (${(data.confidence * 100).toFixed(0)}%)`;
  confBar.style.width = `${Math.min(data.confidence * 100, 100)}%`;

  // Live overlay
  const overlay = document.getElementById('liveOverlay');
  const badge = document.getElementById('liveBadge');
  overlay.className = `overlay-status overlay-${data.alarm_level}`;
  overlay.textContent = data.alarm_label;
  badge.className = `badge badge-${data.alarm_level}`;
  badge.textContent = data.alarm_label;

  // Speed
  document.getElementById('liveSpeed').textContent = `${data.speed_ms.toFixed(1)} ms`;
  document.getElementById('liveTimestamp').textContent = new Date().toLocaleString('zh-CN');

  // Sensors
  document.getElementById('sensorConf').textContent = `${(data.confidence * 100).toFixed(0)}%`;
  document.getElementById('sensorConf').style.color = data.confidence > 0.7 ? 'var(--accent-red)' : data.confidence > 0.5 ? 'var(--accent-orange)' : 'var(--accent-green)';
  document.getElementById('sensorTemp').textContent = data.temporal_score.toFixed(2);
  document.getElementById('sensorSmoke').textContent = `${data.speed_ms.toFixed(0)}ms`;

  // Bounding boxes overlay
  const boxContainer = document.getElementById('liveBoxes');
  boxContainer.innerHTML = '';
  if (data.boxes && data.boxes.length > 0) {
    const wrapper = document.getElementById('videoWrapper');
    const w = wrapper.clientWidth;
    const h = wrapper.clientHeight;
    data.boxes.forEach(box => {
      const el = document.createElement('div');
      el.className = 'bounding-box';
      el.style.left = `${(box.x1 / 640) * w}px`;
      el.style.top = `${(box.y1 / 480) * h}px`;
      el.style.width = `${((box.x2 - box.x1) / 640) * w}px`;
      el.style.height = `${((box.y2 - box.y1) / 480) * h}px`;
      boxContainer.appendChild(el);
    });
  }

  // Add to mini history if fire
  if (data.has_fire) {
    prependMiniHistory(data);
  }
}

function prependMiniHistory(data) {
  const list = document.getElementById('miniHistory');
  // Remove placeholder
  if (list.children.length === 1 && list.children[0].textContent.includes('暂无')) {
    list.innerHTML = '';
  }

  const item = document.createElement('div');
  item.className = 'history-item';
  const colors = { safe: 'var(--accent-green)', warning: 'var(--accent-orange)', alert: 'var(--accent-red)', critical: 'var(--accent-red)' };
  item.innerHTML = `
    <div class="history-indicator" style="background:${colors[data.alarm_level] || colors.safe}"></div>
    <div class="history-info">
      <div class="history-level" style="color:${colors[data.alarm_level] || colors.safe}">${data.alarm_label}</div>
      <div class="history-time">${new Date().toLocaleTimeString('zh-CN')} · 置信度 ${(data.confidence * 100).toFixed(0)}%</div>
    </div>
  `;
  list.insertBefore(item, list.firstChild);
  if (list.children.length > 20) list.lastChild.remove();
}

// Navigation
function showPage(page) {
  currentPage = page;
  document.querySelectorAll('.page').forEach(p => p.classList.add('hidden'));
  document.getElementById(`page-${page}`).classList.remove('hidden');
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.querySelector(`.nav-item[data-page="${page}"]`).classList.add('active');

  if (page === 'history') loadHistory();
  if (page === 'stats') loadStats();
  if (page === 'settings') loadSettings();
}

document.querySelectorAll('.nav-item').forEach(item => {
  item.addEventListener('click', () => showPage(item.dataset.page));
});

// Camera switching
document.getElementById('cameraSelect').addEventListener('change', async (e) => {
  const id = parseInt(e.target.value);
  const res = await fetch(`${API_BASE}/api/cameras/${id}/switch`, { method: 'POST' });
  const data = await res.json();
  if (data.success) {
    showToast(`已切换到摄像头 ${id + 1}`, 'success');
    document.getElementById('videoFeed').src = '/video_feed?' + Date.now();
  } else {
    showToast('切换失败: ' + data.message, 'error');
  }
});

async function loadCameras() {
  try {
    const res = await fetch(`${API_BASE}/api/cameras`);
    const data = await res.json();
    const select = document.getElementById('cameraSelect');
    select.innerHTML = '';
    data.cameras.forEach(cam => {
      const opt = document.createElement('option');
      opt.value = cam.index;
      opt.textContent = cam.name;
      select.appendChild(opt);
    });
  } catch (e) {
    console.error('Failed to load cameras:', e);
  }
}

// Image upload
document.getElementById('uploadArea').addEventListener('click', () => {
  document.getElementById('uploadInput').click();
});

document.getElementById('uploadArea').addEventListener('dragover', (e) => {
  e.preventDefault();
  document.getElementById('uploadArea').style.borderColor = 'var(--accent-blue)';
});

document.getElementById('uploadArea').addEventListener('dragleave', () => {
  document.getElementById('uploadArea').style.borderColor = '';
});

document.getElementById('uploadArea').addEventListener('drop', (e) => {
  e.preventDefault();
  document.getElementById('uploadArea').style.borderColor = '';
  const files = e.dataTransfer.files;
  if (files.length) handleUpload(files[0]);
});

document.getElementById('uploadInput').addEventListener('change', (e) => {
  if (e.target.files.length) handleUpload(e.target.files[0]);
});

async function handleUpload(file) {
  const preview = document.getElementById('uploadPreview');
  const resultDiv = document.getElementById('uploadResult');

  const reader = new FileReader();
  reader.onload = (e) => {
    preview.innerHTML = `<img src="${e.target.result}" alt="preview">`;
    preview.classList.remove('hidden');
  };
  reader.readAsDataURL(file);

  const formData = new FormData();
  formData.append('file', file);

  showToast('正在检测...', 'info');
  try {
    const res = await fetch(`${API_BASE}/api/detect-image`, { method: 'POST', body: formData });
    const data = await res.json();
    if (data.success) {
      const r = data.result;
      const color = r.alarm_level === 'safe' ? 'var(--accent-green)' : r.alarm_level === 'warning' ? 'var(--accent-orange)' : 'var(--accent-red)';
      resultDiv.innerHTML = `
        <div class="alarm-banner ${r.alarm_level}" style="margin-bottom:12px;">
          <div>${r.alarm_label} · 置信度 ${(r.confidence * 100).toFixed(1)}%</div>
          <div class="confidence-bar"><div class="confidence-fill" style="width:${Math.min(r.confidence * 100, 100)}%"></div></div>
        </div>
        <div style="font-size:12px; color:var(--text-secondary); line-height:1.8;">
          <div>检测耗时: ${r.speed_ms}ms</div>
          <div>时序评分: ${r.temporal_score}</div>
          <div>检测到目标框: ${r.boxes.length} 个</div>
        </div>
      `;
      showToast(`检测完成: ${r.alarm_label}`, r.alarm_level === 'safe' ? 'success' : 'error');
    } else {
      resultDiv.innerHTML = `<div class="alarm-banner alert"><div>检测失败: ${data.message}</div></div>`;
      showToast(data.message, 'error');
    }
  } catch (e) {
    resultDiv.innerHTML = `<div class="alarm-banner alert"><div>请求异常</div></div>`;
    showToast('上传检测失败', 'error');
  }
}

// History
async function loadHistory(filter = 'all') {
  const list = document.getElementById('historyList');
  list.innerHTML = '<div style="text-align:center; padding:40px; color:var(--text-secondary);">加载中...</div>';

  try {
    let url = `${API_BASE}/api/history?limit=200`;
    if (filter === 'fire') url += '&has_fire=true';
    const res = await fetch(url);
    const data = await res.json();

    if (data.records.length === 0) {
      list.innerHTML = '<div style="text-align:center; padding:40px; color:var(--text-secondary);">暂无记录</div>';
      return;
    }

    list.innerHTML = '';
    data.records.forEach(r => {
      const colors = { safe: 'var(--accent-green)', warning: 'var(--accent-orange)', alert: 'var(--accent-red)', critical: 'var(--accent-red)' };
      const item = document.createElement('div');
      item.className = 'history-item';
      item.innerHTML = `
        <div class="history-indicator" style="background:${colors[r.alarm_level] || colors.safe}"></div>
        <div class="history-info">
          <div class="history-level" style="color:${colors[r.alarm_level] || colors.safe}">${r.alarm_label || r.alarm_level}</div>
          <div class="history-time">${new Date(r.timestamp).toLocaleString('zh-CN')} · 置信度 ${(r.confidence * 100).toFixed(0)}%</div>
        </div>
        <div style="font-size:11px; color:var(--text-secondary);">${r.speed_ms.toFixed(0)}ms</div>
      `;
      list.appendChild(item);
    });
  } catch (e) {
    list.innerHTML = '<div style="text-align:center; padding:40px; color:var(--accent-red);">加载失败</div>';
  }
}

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    loadHistory(btn.dataset.filter);
  });
});

function clearHistory() {
  document.getElementById('miniHistory').innerHTML = '<div style="text-align:center; padding:20px; color:var(--text-secondary); font-size:12px;">暂无事件</div>';
  showToast('本地历史已清空', 'info');
}

// Stats
async function loadStats() {
  try {
    const res = await fetch(`${API_BASE}/api/stats`);
    const data = await res.json();
    document.getElementById('statTotal').textContent = data.total_detections;
    document.getElementById('statFire').textContent = data.fire_detections;
    document.getElementById('statSafe').textContent = data.safe_detections;
    document.getElementById('statRatio').textContent = data.fire_ratio + '%';
  } catch (e) {
    console.error('Stats load failed:', e);
  }
}

// Settings
async function loadSettings() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    const data = await res.json();
    document.getElementById('modelInfo').innerHTML = `
      <div>模型状态: ${data.model_loaded ? '<span style="color:var(--accent-green)">已加载</span>' : '<span style="color:var(--accent-orange)">未加载</span>'}</div>
      <div>模型路径: ${data.model_path || '无'}</div>
      <div>推理设备: ${data.device}</div>
      <div>服务时间: ${new Date(data.timestamp).toLocaleString('zh-CN')}</div>
    `;
    document.getElementById('systemInfo').innerHTML = `
      <div>后端: FastAPI + WebSocket</div>
      <div>前端: 纯 HTML/JS (无构建依赖)</div>
      <div>数据库: SQLite</div>
      <div>浏览器: ${navigator.userAgent.split(' ').pop()}</div>
    `;
    document.getElementById('liveModelInfo').textContent = data.model_loaded ? `模型已加载 · ${data.device}` : '模型未加载 · 仅CV检测';
  } catch (e) {
    document.getElementById('modelInfo').textContent = '无法获取系统信息';
  }
}

// FPS counter
function startFPSCounter() {
  fpsInterval = setInterval(() => {
    const now = Date.now();
    const elapsed = (now - lastUpdateTime) / 1000;
    if (elapsed > 2) {
      document.getElementById('sensorFPS').textContent = '0';
      document.getElementById('connStatus').className = 'status-pill warning';
      document.getElementById('connText').textContent = '卡顿';
    }
    // Actual FPS from MJPEG stream is hard to count; use WS message rate as proxy
    document.getElementById('sensorFPS').textContent = 'Live';
  }, 1000);
}

// Snapshot button
document.getElementById('btnSnapshot').addEventListener('click', () => {
  const video = document.getElementById('videoFeed');
  const canvas = document.createElement('canvas');
  canvas.width = video.naturalWidth || 640;
  canvas.height = video.naturalHeight || 480;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0);
  const link = document.createElement('a');
  link.download = `snapshot_${Date.now()}.jpg`;
  link.href = canvas.toDataURL('image/jpeg');
  link.click();
  showToast('截图已保存', 'success');
});

// Init
window.addEventListener('DOMContentLoaded', () => {
  connectWS();
  loadCameras();
  startFPSCounter();
  // Periodic status request via WS
  setInterval(requestStatus, 800);
  setInterval(sendPing, 15000);
});
