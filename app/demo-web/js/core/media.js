/* RAMM.py WasteDet 95 - Media Sources (ITERA Dataset, Bulk, Photo, Video, Webcam) */

function initDatasetSamples() {
  const select = document.getElementById('sampleSelect');
  const samples = (window.WasteDet && window.WasteDet.DATASET_SAMPLES) || [];
  if (!select || !samples.length) return;

  select.innerHTML = '';

  const grpReal = document.createElement('optgroup');
  grpReal.label = 'Dataset Uji Asli ITERA (Ground Truth)';
  samples.forEach((s) => {
    const opt = document.createElement('option');
    opt.value = `itera:${s.id}`;
    opt.textContent = s.name;
    grpReal.appendChild(opt);
  });
  select.appendChild(grpReal);

  const grpSynth = document.createElement('optgroup');
  grpSynth.label = 'Simulasi Sintetis Kampus';
  [
    ['grass', 'Simulasi_01_Botol_Rumput_ITERA'],
    ['paving', 'Simulasi_02_Botol_Paving_Koridor'],
    ['lowlight', 'Simulasi_03_Botol_LowLight_Sore']
  ].forEach(([val, label]) => {
    const opt = document.createElement('option');
    opt.value = val;
    opt.textContent = label;
    grpSynth.appendChild(opt);
  });
  select.appendChild(grpSynth);

  select.value = `itera:${samples[0].id}`;
}

/* =========================================================================
   MEDIA SOURCES: GALERI SAMPEL, DATASET BULK, FOTO, VIDEO, WEBCAM
   ========================================================================= */
function handleMediaModeChange(mode) {
  stopLiveLoops();
  if (mode !== 'webcam') stopWebcam();
  if (mode !== 'video') pauseVideoOnly();

  state.mediaMode = mode;
  ['sample', 'photo', 'video', 'webcam'].forEach(m => {
    document.getElementById(`mediaPanel-${m}`).classList.toggle('hidden', m !== mode);
  });

  if (mode === 'sample') {
    loadSelectedSample();
  }
}

function stopLiveLoops() {
  if (state.liveLoopId) {
    cancelAnimationFrame(state.liveLoopId);
    state.liveLoopId = null;
  }
}

function setSourceFromDrawable(drawable, natW, natH) {
  const maxW = 480;
  let w = natW, h = natH;
  if (w > maxW) {
    h = Math.round((h * maxW) / w);
    w = maxW;
  }
  if (h > 420) {
    w = Math.round((w * 420) / h);
    h = 420;
  }
  state.width = w;
  state.height = h;
  workCanvas.width = w;
  workCanvas.height = h;
  workCtx.drawImage(drawable, 0, 0, w, h);
  state.sourceImageData = workCtx.getImageData(0, 0, w, h);
  runPipelineNow();
}

// Procedural Synthetic Campus ITERA Scenes
function drawPlasticBottle(ctx, cx, cy, scale, angleRad, labelColor, bodyTint, darkFactor) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angleRad);
  ctx.scale(scale, scale);

  // Soft ground shadow
  ctx.fillStyle = `rgba(0, 0, 0, ${0.28 * darkFactor})`;
  ctx.beginPath();
  ctx.ellipse(4, 14, 34, 9, 0, 0, Math.PI * 2);
  ctx.fill();

  // Bottle Body (Translucent PET with specular highlight)
  const bodyGrad = ctx.createLinearGradient(0, -14, 0, 14);
  bodyGrad.addColorStop(0, bodyTint);
  bodyGrad.addColorStop(0.35, `rgba(245, 252, 255, ${0.92 * darkFactor})`);
  bodyGrad.addColorStop(0.7, bodyTint);
  bodyGrad.addColorStop(1, `rgba(170, 210, 235, ${0.85 * darkFactor})`);
  ctx.fillStyle = bodyGrad;
  ctx.beginPath();
  ctx.roundRect(-28, -13, 46, 26, 5);
  ctx.fill();

  // Bottle Neck
  ctx.fillStyle = `rgba(220, 240, 255, ${0.9 * darkFactor})`;
  ctx.beginPath();
  ctx.moveTo(18, -12);
  ctx.lineTo(30, -6);
  ctx.lineTo(30, 6);
  ctx.lineTo(18, 12);
  ctx.closePath();
  ctx.fill();

  // Bottle Cap (Blue / Red)
  ctx.fillStyle = labelColor;
  ctx.fillRect(30, -6.5, 9, 13);

  // Bottle Label Band
  ctx.fillStyle = labelColor;
  ctx.fillRect(-10, -13, 18, 26);

  // Bright Specular Glint Strip (classic plastic reflection)
  ctx.fillStyle = `rgba(255, 255, 255, ${0.88 * darkFactor})`;
  ctx.fillRect(-24, -9, 38, 4);

  ctx.restore();
}

function loadSelectedSample() {
  const val = document.getElementById('sampleSelect').value;
  state.activeSampleGt = [];

  // 1. Real ITERA dataset sample (from js/data/samples.js)
  if (val.startsWith('itera:')) {
    const id = val.slice(6);
    const samples = (window.WasteDet && window.WasteDet.DATASET_SAMPLES) || [];
    const sample = samples.find(s => s.id === id);
    if (sample) {
      state.activeSampleGt = sample.gtBoxes || [];
      const img = new Image();
      img.onload = () => {
        setSourceFromDrawable(img, img.naturalWidth || img.width, img.naturalHeight || img.height);
      };
      img.onerror = () => {
        if (sample.assetPath && img.src !== sample.assetPath) {
          img.src = sample.assetPath;
        }
      };
      img.src = sample.dataUrl || sample.assetPath;
      return;
    }
  }

  // 2. User bulk-loaded dataset photo
  if (state.datasetImages[val]) {
    const img = state.datasetImages[val];
    setSourceFromDrawable(img, img.naturalWidth || img.width, img.naturalHeight || img.height);
    return;
  }

  const w = 480, h = 320;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');

  if (val === 'grass') {
    // 01_Botol_Rumput_ITERA: Textured green campus lawn
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, '#3a6b2c');
    grad.addColorStop(1, '#264d1d');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    // Grass blade texture
    for (let i = 0; i < 1600; i++) {
      const gx = (Math.sin(i * 19.1) * 0.5 + 0.5) * w;
      const gy = (Math.cos(i * 31.7) * 0.5 + 0.5) * h;
      ctx.strokeStyle = i % 3 === 0 ? '#4d8538' : (i % 3 === 1 ? '#2e5922' : '#599442');
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(gx, gy);
      ctx.lineTo(gx + ((i % 5) - 2) * 2, gy - 7 - (i % 5));
      ctx.stroke();
    }

    drawPlasticBottle(ctx, 155, 130, 1.15, -0.35, '#0066CC', 'rgba(205,235,255,0.88)', 1.0);
    drawPlasticBottle(ctx, 325, 210, 1.05, 0.45, '#D62828', 'rgba(220,240,255,0.85)', 1.0);
    drawPlasticBottle(ctx, 250, 80, 0.85, 0.15, '#0077B6', 'rgba(215,240,255,0.86)', 1.0);

  } else if (val === 'paving') {
    // 02_Botol_Paving_Koridor: Gray concrete paving blocks
    ctx.fillStyle = '#7b7f85';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#5a5e63';
    ctx.lineWidth = 2;
    for (let y = 0; y < h; y += 32) {
      const offset = (y / 32) % 2 === 0 ? 0 : 24;
      for (let x = -24; x < w + 24; x += 48) {
        ctx.fillStyle = ((x + y) % 96 === 0) ? '#84888e' : '#74787e';
        ctx.fillRect(x + offset, y, 46, 30);
        ctx.strokeRect(x + offset, y, 46, 30);
      }
    }
    drawPlasticBottle(ctx, 165, 165, 1.2, 0.25, '#0077CC', 'rgba(225,245,255,0.92)', 1.0);
    drawPlasticBottle(ctx, 340, 120, 0.95, -0.55, '#E63946', 'rgba(230,245,255,0.9)', 1.0);

  } else {
    // 03_Botol_LowLight_Sore: Dim twilight campus ground needing CLAHE + Gaussian
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, '#192917');
    grad.addColorStop(1, '#101a0f');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    for (let i = 0; i < 900; i++) {
      const gx = (Math.sin(i * 17.3) * 0.5 + 0.5) * w;
      const gy = (Math.cos(i * 29.1) * 0.5 + 0.5) * h;
      ctx.strokeStyle = i % 2 === 0 ? '#243b20' : '#152413';
      ctx.beginPath();
      ctx.moveTo(gx, gy);
      ctx.lineTo(gx + 2, gy - 6);
      ctx.stroke();
    }
    drawPlasticBottle(ctx, 175, 160, 1.18, -0.25, '#0055AA', 'rgba(130,155,175,0.85)', 0.62);
    drawPlasticBottle(ctx, 325, 185, 1.02, 0.4, '#AA2222', 'rgba(135,160,180,0.85)', 0.62);

    // Add low-light sensor noise
    const id = ctx.getImageData(0, 0, w, h);
    for (let i = 0; i < id.data.length; i += 4) {
      const n = ((Math.sin(i * 12.9898) * 43758.5453) % 1 - 0.5) * 18;
      id.data[i] = clamp(id.data[i] + n);
      id.data[i + 1] = clamp(id.data[i + 1] + n);
      id.data[i + 2] = clamp(id.data[i + 2] + n);
    }
    ctx.putImageData(id, 0, 0);
  }

  setSourceFromDrawable(c, w, h);
}

function handleBulkDatasetUpload(event) {
  const files = Array.from(event.target.files || []);
  if (!files.length) return;
  const select = document.getElementById('sampleSelect');
  let firstKey = null;

  files.forEach((file, idx) => {
    const key = `ds_${Date.now()}_${idx}`;
    if (!firstKey) firstKey = key;
    const reader = new FileReader();
    reader.onload = (e) => {
      const img = new Image();
      img.onload = () => {
        state.datasetImages[key] = img;
        const opt = document.createElement('option');
        opt.value = key;
        opt.textContent = `[Dataset] ${file.name}`;
        select.appendChild(opt);
        if (key === firstKey) {
          document.querySelector('input[name="mediaMode"][value="sample"]').checked = true;
          handleMediaModeChange('sample');
          select.value = key;
          loadSelectedSample();
        }
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  });
  document.getElementById('statusBarText').textContent = `${files.length} foto dataset ITERA ditambahkan ke Galeri Sampel.`;
}

function handleSinglePhotoUpload(event) {
  state.activeSampleGt = [];
  const file = event.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = (e) => {
    const img = new Image();
    img.onload = () => {
      setSourceFromDrawable(img, img.naturalWidth || img.width, img.naturalHeight || img.height);
      document.getElementById('statusBarText').textContent = `Foto "${file.name}" dimuat.`;
    };
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

// Video Controls
function handleVideoUpload(event) {
  state.activeSampleGt = [];
  const file = event.target.files[0];
  if (!file) return;
  if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
  state.videoUrl = URL.createObjectURL(file);
  const vid = document.getElementById('hiddenVideo');
  vid.src = state.videoUrl;
  vid.loop = document.getElementById('chkVidLoop').checked;
  vid.onloadedmetadata = () => {
    document.getElementById('btnVidPlay').disabled = false;
    document.getElementById('btnVidStep').disabled = false;
    document.getElementById('rngVidSeek').disabled = false;
    document.getElementById('vidTimeDur').textContent = formatTime(vid.duration);
    vid.currentTime = 0.05;
  };
  vid.onseeked = () => {
    if (!state.videoPlaying && vid.videoWidth > 0) {
      setSourceFromDrawable(vid, vid.videoWidth, vid.videoHeight);
      updateVideoSeekUI(vid);
    }
  };
}

function formatTime(sec) {
  if (!isFinite(sec)) return '00:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function updateVideoSeekUI(vid) {
  document.getElementById('vidTimeCur').textContent = formatTime(vid.currentTime);
  if (vid.duration > 0) {
    document.getElementById('rngVidSeek').value = ((vid.currentTime / vid.duration) * 100).toFixed(1);
  }
}

function toggleVideoPlay() {
  const vid = document.getElementById('hiddenVideo');
  const btn = document.getElementById('btnVidPlay');
  if (state.videoPlaying) {
    pauseVideoOnly();
  } else {
    vid.play();
    state.videoPlaying = true;
    btn.textContent = '⏸ Pause';
    runVideoFrameLoop();
  }
}

function pauseVideoOnly() {
  const vid = document.getElementById('hiddenVideo');
  if (vid) vid.pause();
  state.videoPlaying = false;
  const btn = document.getElementById('btnVidPlay');
  if (btn) btn.textContent = '▶ Play';
  stopLiveLoops();
}

function stepVideoFrame() {
  pauseVideoOnly();
  const vid = document.getElementById('hiddenVideo');
  if (vid && vid.duration) {
    vid.currentTime = Math.min(vid.duration, vid.currentTime + 0.1);
  }
}

function updateVideoLoop() {
  const vid = document.getElementById('hiddenVideo');
  if (vid) vid.loop = document.getElementById('chkVidLoop').checked;
}

function seekVideo(pct) {
  const vid = document.getElementById('hiddenVideo');
  if (vid && vid.duration) {
    vid.currentTime = (parseFloat(pct) / 100) * vid.duration;
  }
}

function runVideoFrameLoop() {
  const vid = document.getElementById('hiddenVideo');
  if (!state.videoPlaying || vid.paused || vid.ended) {
    pauseVideoOnly();
    return;
  }
  if (!state.isProcessing && vid.videoWidth > 0) {
    updateVideoSeekUI(vid);
    setSourceFromDrawable(vid, vid.videoWidth, vid.videoHeight);
  }
  state.liveLoopId = requestAnimationFrame(runVideoFrameLoop);
}

// Webcam Controls
async function startWebcam() {
  state.activeSampleGt = [];
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showSystemMessage('Kamera Tidak Didukung', 'Browser tidak mendukung getUserMedia atau konteks halaman bukan localhost/HTTPS.');
    return;
  }
  try {
    stopWebcam();
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false });
    state.webcamStream = stream;
    const vid = document.getElementById('webcamVideo');
    vid.srcObject = stream;
    await vid.play();
    document.getElementById('btnCamStart').disabled = true;
    document.getElementById('btnCamStop').disabled = false;
    document.getElementById('camStatusText').textContent = 'Kamera Web aktif (Live Deteksi)...';
    runWebcamLoop();
  } catch (err) {
    showSystemMessage('Akses Kamera Gagal', `Gagal membuka kamera: ${err.message || err.name}`);
  }
}

function runWebcamLoop() {
  const vid = document.getElementById('webcamVideo');
  if (!state.webcamStream) return;
  if (!state.isProcessing && vid.videoWidth > 0) {
    setSourceFromDrawable(vid, vid.videoWidth, vid.videoHeight);
  }
  state.liveLoopId = requestAnimationFrame(runWebcamLoop);
}

function stopWebcam() {
  stopLiveLoops();
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach(t => t.stop());
    state.webcamStream = null;
  }
  const vid = document.getElementById('webcamVideo');
  if (vid) vid.srcObject = null;
  const b1 = document.getElementById('btnCamStart');
  const b2 = document.getElementById('btnCamStop');
  if (b1) b1.disabled = false;
  if (b2) b2.disabled = true;
  const st = document.getElementById('camStatusText');
  if (st) st.textContent = 'Kamera nonaktif.';
}
