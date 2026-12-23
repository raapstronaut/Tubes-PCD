/* RAMM.py WasteDet 95 - Core State & UI Helpers */
/* =========================================================================
   APPLICATION STATE & OFF-SCREEN BUFFERS
   ========================================================================= */
/* RAMM.py WasteDet Studio - Core State, Theme & UI Helpers */
const state = {
  width: 480,
  height: 320,
  sourceImageData: null,
  overlayImageData: null,
  lastResult: null,
  lastDetections: [],
  lastExecMs: 0,
  activeTab: 'detector',
  viewMode: 'overlay',
  mediaMode: 'sample',
  engineMode: 'pcd',
  splitRatio: 0.5,
  isDraggingSplit: false,
  ablationDirty: true,
  rafPending: false,
  isProcessing: false,
  // Bulk uploaded dataset images stored in memory
  datasetImages: {},
  // Video & Webcam loop state
  videoPlaying: false,
  videoUrl: null,
  webcamStream: null,
  liveLoopId: null,
  // ONNX Runtime Web session
  onnxSession: null,
  onnxInputName: 'images',
  onnxModelName: '',
  // Real ITERA dataset Ground Truth boxes for active sample
  activeSampleGt: [],
  showGroundTruth: true
};

const workCanvas = document.createElement('canvas');
const workCtx = workCanvas.getContext('2d', { willReadFrequently: true });
const yoloCanvas = document.createElement('canvas');
yoloCanvas.width = 640;
yoloCanvas.height = 640;
const yoloCtx = yoloCanvas.getContext('2d', { willReadFrequently: true });

/* =========================================================================
   INITIALIZATION & UI HELPERS
   ========================================================================= */
window.onload = function () {
  // Configure ONNX Runtime Web for safe local execution without SharedArrayBuffer
  if (typeof ort !== 'undefined' && ort.env && ort.env.wasm) {
    ort.env.wasm.numThreads = 1;
  }
  updateTrayClock();
  if (document.getElementById('trayClock')) {
    setInterval(updateTrayClock, 15000);
  }
  initTheme();
  setupSplitSliderEvents();
  if (typeof initDatasetSamples === 'function') initDatasetSamples();
  if (typeof renderBenchmarkSummary === 'function') renderBenchmarkSummary();
  loadSelectedSample();
};

function initTheme() {
  const saved = localStorage.getItem('wastedet-theme') || 'light';
  applyTheme(saved);
}

function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  const iconSun = document.getElementById('iconSun');
  const iconMoon = document.getElementById('iconMoon');
  if (iconSun) iconSun.classList.toggle('hidden', theme !== 'dark');
  if (iconMoon) iconMoon.classList.toggle('hidden', theme === 'dark');
}

function toggleTheme() {
  const current = document.documentElement.getAttribute('data-theme') || 'light';
  const next = current === 'dark' ? 'light' : 'dark';
  applyTheme(next);
  try {
    localStorage.setItem('wastedet-theme', next);
  } catch (e) {
    // Ignore storage errors in restricted contexts
  }
}

function updateTrayClock() {
  const clockEl = document.getElementById('trayClock');
  if (!clockEl) return;
  const now = new Date();
  let h = now.getHours();
  const m = String(now.getMinutes()).padStart(2, '0');
  const ampm = h >= 12 ? 'PM' : 'AM';
  h = h % 12 || 12;
  clockEl.textContent = `${String(h).padStart(2, '0')}:${m} ${ampm}`;
}

function showSystemMessage(title, msg) {
  document.getElementById('modalTitle').textContent = title;
  document.getElementById('modalBody').textContent = msg;
  document.getElementById('retroModal').classList.remove('hidden');
}

function closeSystemMessage() {
  document.getElementById('retroModal').classList.add('hidden');
}

function toggleMinimizeWindow() {
  const win = document.getElementById('mainAppWindow');
  const btn = document.getElementById('taskbarAppBtn');
  if (win) win.classList.add('hidden');
  if (btn) btn.classList.remove('active');
}

function restoreMainWindow() {
  const win = document.getElementById('mainAppWindow');
  const btn = document.getElementById('taskbarAppBtn');
  if (win) win.classList.remove('hidden');
  if (btn) btn.classList.add('active');
}

function toggleMaximizeWindow() {
  const win = document.getElementById('mainAppWindow');
  if (win) win.classList.toggle('max-w-6xl');
}

function triggerUploadPhoto() {
  document.querySelector('input[name="mediaMode"][value="photo"]').checked = true;
  handleMediaModeChange('photo');
  document.getElementById('photoInput').click();
}

function switchTab(tabName) {
  state.activeTab = tabName;
  ['detector', 'mask', 'stats', 'compare'].forEach(t => {
    document.getElementById(`tab-${t}`).classList.add('hidden');
    document.getElementById(`tabBtn-${t}`).classList.remove('active');
  });
  document.getElementById(`tab-${tabName}`).classList.remove('hidden');
  document.getElementById(`tabBtn-${tabName}`).classList.add('active');

  if (tabName === 'compare' && state.ablationDirty) {
    runAblationStudyNow();
  }
}

function clamp(v) {
  return v < 0 ? 0 : (v > 255 ? 255 : v);
}
