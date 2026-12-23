/* RAMM.py WasteDet 95 - Engine Mode, Presets, & ONNX Loader */
/* =========================================================================
   ENGINE MODE, PRESETS, & ONNX MODEL LOADER
   ========================================================================= */
function handleEngineModeChange(mode) {
  state.engineMode = mode;
  const isHybrid = mode === 'hybrid';
  document.getElementById('hybridNoticeBanner').classList.toggle('hidden', !(isHybrid && !state.onnxSession));
  document.getElementById('toolbarEngineBadge').textContent = isHybrid ? 'ENGINE: HYBRID-YOLO11.ONNX' : 'ENGINE: PCD-KLASIK.DLL';
  document.getElementById('statusBarEngine').textContent = isHybrid ? 'Mode: Hybrid (YOLOv11n + PCD)' : 'Mode: PCD Klasik';
  schedulePipeline();
}

function handleModelVariantChange(variant) {
  document.getElementById('chkPreproc').checked = (variant === 'clahe');
  schedulePipeline();
}

async function handleOnnxFileUpload(event) {
  const file = event.target.files[0];
  if (!file) return;
  if (typeof ort === 'undefined') {
    showSystemMessage('ONNX Runtime Tidak Tersedia', 'Library onnxruntime-web gagal dimuat. Pastikan koneksi internet tersedia saat pertama membuka halaman.');
    return;
  }

  const badge = document.getElementById('onnxStatusBadge');
  document.getElementById('onnxFileName').textContent = file.name;
  badge.textContent = 'MEMUAT...';
  badge.style.backgroundColor = '#CC8800';

  try {
    const arrayBuffer = await file.arrayBuffer();
    const session = await ort.InferenceSession.create(new Uint8Array(arrayBuffer), {
      executionProviders: ['wasm']
    });
    state.onnxSession = session;
    state.onnxInputName = session.inputNames[0] || 'images';
    state.onnxModelName = file.name;

    badge.textContent = 'SIAP';
    badge.style.backgroundColor = '#008000';

    // Auto-switch to Hybrid mode when user loads a .onnx file
    document.querySelector('input[name="engineMode"][value="hybrid"]').checked = true;
    handleEngineModeChange('hybrid');
    document.getElementById('statusBarText').textContent = `Model YOLOv11n "${file.name}" siap diinferensikan secara lokal!`;
  } catch (err) {
    state.onnxSession = null;
    badge.textContent = 'GAGAL';
    badge.style.backgroundColor = '#AA0000';
    showSystemMessage('Gagal Memuat Model ONNX', `Pastikan file adalah YOLOv11n .onnx yang valid (opset 12-17).\nDetail: ${err.message}`);
  }
}

function applyHsvPreset(preset) {
  if (preset === 'campus') {
    document.getElementById('rngGrassSup').value = 75;
    document.getElementById('rngVThresh').value = 165;
    document.getElementById('rngSThresh').value = 70;
  } else if (preset === 'clearlabel') {
    document.getElementById('rngGrassSup').value = 60;
    document.getElementById('rngVThresh').value = 150;
    document.getElementById('rngSThresh').value = 90;
  }
  schedulePipeline();
}

function setHsvCustomAndRun() {
  document.getElementById('hsvPresetSelect').value = 'custom';
  schedulePipeline();
}

function resetDefaults() {
  document.getElementById('chkPreproc').checked = true;
  document.getElementById('rngClahe').value = 2.0;
  document.getElementById('rngGauss').value = 1;
  document.getElementById('chkColorSeg').checked = true;
  document.getElementById('hsvPresetSelect').value = 'campus';
  document.getElementById('rngGrassSup').value = 75;
  document.getElementById('rngVThresh').value = 165;
  document.getElementById('rngSThresh').value = 70;
  document.getElementById('chkMorph').checked = true;
  document.getElementById('morphKernelSelect').value = '3';
  document.getElementById('rngOpenIter').value = 1;
  document.getElementById('rngCloseIter').value = 2;
  document.getElementById('chkContourFilter').checked = true;
  document.getElementById('rngMinArea').value = 350;
  document.getElementById('rngMaxAreaPct').value = 35;
  document.getElementById('rngYoloConf').value = 0.35;
  document.getElementById('rngYoloIou').value = 0.45;
  schedulePipeline();
}
