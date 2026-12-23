/* RAMM.py WasteDet 95 - Reactive Pipeline, Visualizers, Ablation, & Export */
/* =========================================================================
   REACTIVE PIPELINE CONTROLLER
   ========================================================================= */
function readOptions() {
  const opts = {
    usePreproc: document.getElementById('chkPreproc').checked,
    clahe: parseFloat(document.getElementById('rngClahe').value),
    gaussRadius: parseInt(document.getElementById('rngGauss').value, 10),
    useColorSeg: document.getElementById('chkColorSeg').checked,
    grassSup: parseInt(document.getElementById('rngGrassSup').value, 10),
    vThresh: parseInt(document.getElementById('rngVThresh').value, 10),
    sThresh: parseInt(document.getElementById('rngSThresh').value, 10),
    useMorph: document.getElementById('chkMorph').checked,
    kernelSize: parseInt(document.getElementById('morphKernelSelect').value, 10),
    openIter: parseInt(document.getElementById('rngOpenIter').value, 10),
    closeIter: parseInt(document.getElementById('rngCloseIter').value, 10),
    useContourFilter: document.getElementById('chkContourFilter').checked,
    minArea: parseInt(document.getElementById('rngMinArea').value, 10),
    maxAreaPct: parseInt(document.getElementById('rngMaxAreaPct').value, 10),
    yoloConf: parseFloat(document.getElementById('rngYoloConf').value),
    yoloIou: parseFloat(document.getElementById('rngYoloIou').value)
  };

  document.getElementById('valClahe').textContent = opts.clahe.toFixed(1);
  document.getElementById('valGauss').textContent = `${opts.gaussRadius} px`;
  document.getElementById('valGrassSup').textContent = `${opts.grassSup}%`;
  document.getElementById('valVThresh').textContent = opts.vThresh;
  document.getElementById('valSThresh').textContent = opts.sThresh;
  document.getElementById('valOpenIter').textContent = opts.openIter;
  document.getElementById('valCloseIter').textContent = opts.closeIter;
  document.getElementById('valMinArea').textContent = `${opts.minArea} px²`;
  document.getElementById('valMaxAreaPct').textContent = `${opts.maxAreaPct}%`;
  document.getElementById('valYoloConf').textContent = opts.yoloConf.toFixed(2);
  document.getElementById('valYoloIou').textContent = opts.yoloIou.toFixed(2);

  return opts;
}

function schedulePipeline() {
  if (state.rafPending) return;
  state.rafPending = true;
  requestAnimationFrame(() => {
    state.rafPending = false;
    runPipelineNow();
  });
}

async function runPipelineNow() {
  if (!state.sourceImageData || state.isProcessing) return;
  state.isProcessing = true;

  try {
    const opts = readOptions();
    const w = state.width, h = state.height;
    const t0 = performance.now();

    // Step 1: Preprocessing
    const pre = preprocessImage(state.sourceImageData, opts);
    // Step 2: HSV Color Segmentation
    const rawMask = segmentHSVMask(pre.data, w, h, opts);
    // Step 3: Morphological Opening & Closing
    const morphMask = applyMorphology(rawMask, w, h, opts);

    let detections = [];
    let rejected = [];
    let activeEngineLabel = 'PCD Klasik';

    // Step 4: Hybrid YOLOv11n ONNX OR Classical BFS Contour Detection
    if (state.engineMode === 'hybrid' && state.onnxSession) {
      activeEngineLabel = 'Hybrid (YOLOv11n + PCD)';
      const yoloBoxes = await runYoloOnnxInference(pre.data, w, h, opts.yoloConf, opts.yoloIou);
      for (const box of yoloBoxes) {
        // Run PCD contour extraction inside each detected YOLO bounding box
        const inner = extractContoursBFS(morphMask, w, h, { ...opts, useContourFilter: false }, box);
        let combinedBoundary = [];
        let pixelArea = 0;
        inner.valid.forEach(c => {
          pixelArea += c.area;
          combinedBoundary = combinedBoundary.concat(c.boundary);
        });
        detections.push({
          x: box.x, y: box.y, w: box.w, h: box.h,
          area: pixelArea > 0 ? pixelArea : box.w * box.h,
          perimeter: combinedBoundary.length,
          aspect: box.w / Math.max(1, box.h),
          boundary: combinedBoundary,
          label: 'Botol Plastik',
          method: 'YOLOv11n+PCD',
          score: box.score
        });
      }
    } else {
      const res = extractContoursBFS(morphMask, w, h, opts);
      detections = res.valid;
      rejected = res.rejected;
    }

    const execMs = performance.now() - t0;
    state.lastExecMs = execMs;
    state.lastDetections = detections;
    state.lastResult = { pre, rawMask, morphMask, detections, rejected, activeEngineLabel };
    state.ablationDirty = true;

    // Render Overlay Canvas
    const overlayCanvas = document.getElementById('canvasOverlay');
    renderDetectionOverlay(overlayCanvas, state.sourceImageData, detections, false);
    state.overlayImageData = overlayCanvas.getContext('2d').getImageData(0, 0, w, h);

    // Update Side-by-Side & Split Views
    drawImageDataToCanvas('canvasBefore', state.sourceImageData);
    drawImageDataToCanvas('canvasAfterSide', state.overlayImageData);
    if (state.viewMode === 'split') renderSplitCanvas();

    document.getElementById('overlayCountBadge').textContent = `${detections.length} BOTOL`;

    // Update Tab 2: Layer Masks
    renderLayerMasksTab(rawMask, morphMask, detections, rejected, w, h);

    // Update Tab 3: Statistics & Histogram
    updateStatisticsTab(state.lastResult, execMs, w, h);

    // Update Status Bar
    const fps = execMs > 0 ? (1000 / execMs).toFixed(1) : '60.0';
    document.getElementById('statusBarText').textContent = `Selesai: ${detections.length} botol terdeteksi (${execMs.toFixed(1)} ms | ~${fps} FPS)`;
    document.getElementById('statusBarDim').textContent = `${w}×${h} px`;

    if (state.activeTab === 'compare') {
      runAblationStudyNow();
    }
  } finally {
    state.isProcessing = false;
  }
}

function drawImageDataToCanvas(id, imgData) {
  const c = document.getElementById(id);
  c.width = imgData.width;
  c.height = imgData.height;
  c.getContext('2d').putImageData(imgData, 0, 0);
}

function renderDetectionOverlay(canvas, baseImgData, detections, compact = false) {
  const w = baseImgData.width, h = baseImgData.height;
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.putImageData(baseImgData, 0, 0);

  // Draw bright cyan/lime contour pixels first
  const img = ctx.getImageData(0, 0, w, h);
  const d = img.data;
  detections.forEach(det => {
    if (!det.boundary) return;
    for (let i = 0; i < det.boundary.length; i++) {
      const p = det.boundary[i] * 4;
      d[p] = 0; d[p + 1] = 255; d[p + 2] = 220; d[p + 3] = 255;
    }
  });
  ctx.putImageData(img, 0, 0);

  // Draw bounding boxes & retro labels
  detections.forEach((det, idx) => {
    ctx.strokeStyle = '#39FF14';
    ctx.lineWidth = compact ? 1.5 : 2;
    ctx.strokeRect(det.x, det.y, det.w, det.h);

    if (!compact) {
      const text = `#${idx + 1} ${det.label} ${(det.score * 100).toFixed(0)}%`;
      ctx.font = 'bold 11px "Courier New", monospace';
      const tw = ctx.measureText(text).width + 6;
      const ly = det.y > 16 ? det.y - 16 : det.y + 2;
      ctx.fillStyle = '#000080';
      ctx.fillRect(det.x, ly, tw, 15);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(text, det.x + 3, ly + 11);
    }
  });

  // Draw Ground Truth bounding boxes (dashed amber) if available on ITERA test samples
  const showGtEl = document.getElementById('chkShowGt');
  const showGt = !compact && (!showGtEl || showGtEl.checked) && state.activeSampleGt && state.activeSampleGt.length > 0;
  if (showGt) {
    ctx.save();
    ctx.setLineDash([5, 3]);
    ctx.strokeStyle = '#FFD700';
    ctx.lineWidth = 2;
    state.activeSampleGt.forEach((gt, idx) => {
      const gx = Math.round((gt.cx - gt.w / 2) * w);
      const gy = Math.round((gt.cy - gt.h / 2) * h);
      const gw = Math.round(gt.w * w);
      const gh = Math.round(gt.h * h);
      ctx.strokeRect(gx, gy, gw, gh);
      const gtTag = `GT #${idx + 1}`;
      ctx.font = 'bold 10px "Courier New", monospace';
      const tw = ctx.measureText(gtTag).width + 6;
      const ly = Math.min(h - 14, gy + gh + 2);
      ctx.fillStyle = 'rgba(180, 130, 0, 0.9)';
      ctx.fillRect(gx, ly, tw, 13);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(gtTag, gx + 3, ly + 10);
    });
    ctx.restore();
  }
}

function renderLayerMasksTab(rawMask, morphMask, detections, rejected, w, h) {
  const makeMaskImg = (maskArr) => {
    const img = new ImageData(w, h);
    for (let i = 0; i < maskArr.length; i++) {
      const v = maskArr[i], p = i * 4;
      img.data[p] = v; img.data[p + 1] = v; img.data[p + 2] = v; img.data[p + 3] = 255;
    }
    return img;
  };

  drawImageDataToCanvas('canvasMaskRaw', makeMaskImg(rawMask));
  drawImageDataToCanvas('canvasMaskMorph', makeMaskImg(morphMask));

  // Panel 3: Contour & RoI Map (Green = Valid, Red Dashed = Rejected)
  const c3 = document.getElementById('canvasMaskContour');
  c3.width = w; c3.height = h;
  const ctx3 = c3.getContext('2d');
  ctx3.fillStyle = '#101010';
  ctx3.fillRect(0, 0, w, h);

  const cImg = ctx3.getImageData(0, 0, w, h);
  detections.forEach(det => {
    if (!det.boundary) return;
    for (let i = 0; i < det.boundary.length; i++) {
      const p = det.boundary[i] * 4;
      cImg.data[p] = 57; cImg.data[p + 1] = 255; cImg.data[p + 2] = 20; cImg.data[p + 3] = 255;
    }
  });
  ctx3.putImageData(cImg, 0, 0);

  // Rejected noise boxes (red dashed)
  ctx3.save();
  ctx3.setLineDash([4, 3]);
  ctx3.strokeStyle = '#FF3333';
  ctx3.lineWidth = 1.2;
  rejected.forEach(r => ctx3.strokeRect(r.x, r.y, r.w, r.h));
  ctx3.restore();

  // Valid boxes (solid green)
  ctx3.strokeStyle = '#39FF14';
  ctx3.lineWidth = 1.8;
  detections.forEach(det => ctx3.strokeRect(det.x, det.y, det.w, det.h));
}

function updateStatisticsTab(res, execMs, w, h) {
  const totalPx = w * h;
  const fps = execMs > 0 ? (1000 / execMs).toFixed(1) : '60.0';

  document.getElementById('statResolution').textContent = `${w} × ${h} px`;
  document.getElementById('statEngine').textContent = res.activeEngineLabel;
  document.getElementById('statExecFps').textContent = `${execMs.toFixed(1)} ms (~${fps} FPS)`;

  const count = res.detections.length;
  const totalObjArea = res.detections.reduce((s, d) => s + d.area, 0);
  const coveragePct = (totalObjArea / totalPx) * 100;

  // Morphology noise reduction %
  let rawCount = 0, morphCount = 0;
  for (let i = 0; i < totalPx; i++) {
    if (res.rawMask[i]) rawCount++;
    if (res.morphMask[i]) morphCount++;
  }
  const noiseRed = rawCount > 0 ? Math.max(0, ((rawCount - morphCount) / rawCount) * 100) : 0;

  document.getElementById('kpiCount').textContent = count;
  document.getElementById('kpiCoverage').textContent = `${coveragePct.toFixed(2)}%`;
  document.getElementById('kpiAreaPx').textContent = `${totalObjArea} px²`;
  document.getElementById('kpiNoiseRed').textContent = `${noiseRed.toFixed(1)}%`;

  if (res.activeEngineLabel.includes('Hybrid')) {
    const avgConf = count > 0 ? (res.detections.reduce((s, d) => s + d.score, 0) / count) * 100 : 0;
    document.getElementById('kpiAvgTitle').textContent = 'Rata-Rata Confidence';
    document.getElementById('kpiAvgVal').textContent = `${avgConf.toFixed(1)}%`;
    document.getElementById('kpiAvgSub').textContent = 'Skor YOLOv11n ONNX';
  } else {
    const avgArea = count > 0 ? Math.round(totalObjArea / count) : 0;
    document.getElementById('kpiAvgTitle').textContent = 'Rata-Rata Luas';
    document.getElementById('kpiAvgVal').textContent = `${avgArea} px²`;
    document.getElementById('kpiAvgSub').textContent = 'Per kontur botol';
  }

  // Populate Detection Table
  const tbody = document.getElementById('detectionTableBody');
  if (count === 0) {
    tbody.innerHTML = '<tr><td colspan="7" class="text-center text-[#808080] py-3">Tidak ada botol plastik terdeteksi.</td></tr>';
  } else {
    tbody.innerHTML = res.detections.map((d, i) => `
      <tr>
        <td>#${i + 1}</td>
        <td>${d.label}</td>
        <td>${d.method}</td>
        <td>(${d.x}, ${d.y}, ${d.w}, ${d.h})</td>
        <td>${d.area}</td>
        <td>${d.aspect.toFixed(2)}</td>
        <td>${(d.score * 100).toFixed(1)}%</td>
      </tr>
    `).join('');
  }

  renderHistogram(res.pre.YBefore, res.pre.YAfter);
}

function renderHistogram(YBefore, YAfter) {
  const c = document.getElementById('canvasHistogram');
  const ctx = c.getContext('2d');
  const cw = c.width, ch = c.height;
  const hb = new Uint32Array(256), ha = new Uint32Array(256);

  for (let i = 0; i < YBefore.length; i++) {
    hb[Math.round(YBefore[i])]++;
    ha[Math.round(YAfter[i])]++;
  }
  let maxB = 1;
  for (let b = 0; b < 256; b++) {
    if (hb[b] > maxB) maxB = hb[b];
    if (ha[b] > maxB) maxB = ha[b];
  }

  ctx.clearRect(0, 0, cw, ch);
  const bw = cw / 256;
  ctx.fillStyle = 'rgba(128, 128, 128, 0.5)';
  for (let b = 0; b < 256; b++) {
    const bh = (hb[b] / maxB) * (ch - 4);
    ctx.fillRect(b * bw, ch - bh, Math.ceil(bw), bh);
  }
  ctx.fillStyle = 'rgba(16, 132, 208, 0.55)';
  for (let b = 0; b < 256; b++) {
    const bh = (ha[b] / maxB) * (ch - 4);
    ctx.fillRect(b * bw, ch - bh, Math.ceil(bw), bh);
  }
}

/* =========================================================================
   TAB 4: ABLATION STUDY (LAZY-RENDERED 2x3 GRID)
   ========================================================================= */
function runAblationStudyNow() {
  if (!state.sourceImageData || !state.lastResult) return;
  const baseOpts = readOptions();
  const w = state.width, h = state.height;

  // 1. Original
  drawImageDataToCanvas('abCanvas1', state.sourceImageData);
  document.getElementById('abTime1').textContent = '0.0 ms';
  document.getElementById('abCount1').textContent = 'Input Asli';

  // 2. Full Pipeline
  renderDetectionOverlay(document.getElementById('abCanvas2'), state.sourceImageData, state.lastDetections, true);
  document.getElementById('abTime2').textContent = `${state.lastExecMs.toFixed(1)} ms`;
  document.getElementById('abCount2').textContent = `Objek: ${state.lastDetections.length}`;

  const runVariant = (canvasId, timeId, countId, modOpts) => {
    const t = performance.now();
    const pre = preprocessImage(state.sourceImageData, modOpts);
    const rm = segmentHSVMask(pre.data, w, h, modOpts);
    const mm = applyMorphology(rm, w, h, modOpts);
    const res = extractContoursBFS(mm, w, h, modOpts);
    const ms = (performance.now() - t).toFixed(1);
    renderDetectionOverlay(document.getElementById(canvasId), state.sourceImageData, res.valid, true);
    document.getElementById(timeId).textContent = `${ms} ms`;
    document.getElementById(countId).textContent = `Objek: ${res.valid.length}`;
  };

  // 3. Tanpa CLAHE + Gaussian
  runVariant('abCanvas3', 'abTime3', 'abCount3', { ...baseOpts, usePreproc: false });
  // 4. Tanpa Morfologi
  runVariant('abCanvas4', 'abTime4', 'abCount4', { ...baseOpts, useMorph: false });
  // 5. Tanpa Filter Kontur
  runVariant('abCanvas5', 'abTime5', 'abCount5', { ...baseOpts, useContourFilter: false });

  // 6. Deteksi Tepi Sobel Global
  const t6 = performance.now();
  const sobelImg = computeSobelEdgeImage(state.lastResult.pre.YAfter, w, h);
  const ms6 = (performance.now() - t6).toFixed(1);
  drawImageDataToCanvas('abCanvas6', sobelImg);
  document.getElementById('abTime6').textContent = `${ms6} ms`;
  document.getElementById('abCount6').textContent = 'Peta Tepi Sobel';

  state.ablationDirty = false;
}

/* =========================================================================
   DETECTOR VIEW MODES, SPLIT SLIDER, & EXPORT (PNG / CSV)
   ========================================================================= */
function setDetectorViewMode(mode) {
  state.viewMode = mode;
  document.getElementById('viewOverlay').classList.toggle('hidden', mode !== 'overlay');
  document.getElementById('viewSideBySide').classList.toggle('hidden', mode !== 'side');
  document.getElementById('viewSideBySide').classList.toggle('grid', mode === 'side');
  document.getElementById('viewSplitSlider').classList.toggle('hidden', mode !== 'split');
  document.getElementById('viewSplitSlider').classList.toggle('flex', mode === 'split');
  if (mode === 'split') renderSplitCanvas();
}

function renderSplitCanvas() {
  if (!state.sourceImageData || !state.overlayImageData) return;
  const c = document.getElementById('canvasSplit');
  const w = state.width, h = state.height;
  c.width = w; c.height = h;
  const ctx = c.getContext('2d');
  const sx = Math.round(w * state.splitRatio);

  ctx.putImageData(state.overlayImageData, 0, 0);
  if (sx > 0) ctx.putImageData(state.sourceImageData, 0, 0, 0, 0, sx, h);

  const pct = Math.round(state.splitRatio * 100);
  document.getElementById('splitPercentLabel').textContent = `${pct}% / ${100 - pct}%`;
}

function setupSplitSliderEvents() {
  const container = document.getElementById('splitContainer');
  const divider = document.getElementById('splitDivider');

  const updateSplit = (clientX) => {
    const rect = container.getBoundingClientRect();
    let ratio = (clientX - rect.left) / rect.width;
    ratio = Math.max(0.02, Math.min(0.98, ratio));
    state.splitRatio = ratio;
    divider.style.left = `${ratio * 100}%`;
    renderSplitCanvas();
  };

  container.addEventListener('mousedown', (e) => { state.isDraggingSplit = true; updateSplit(e.clientX); });
  window.addEventListener('mousemove', (e) => { if (state.isDraggingSplit) updateSplit(e.clientX); });
  window.addEventListener('mouseup', () => { state.isDraggingSplit = false; });

  container.addEventListener('touchstart', (e) => {
    state.isDraggingSplit = true;
    if (e.touches.length) updateSplit(e.touches[0].clientX);
  }, { passive: true });
  window.addEventListener('touchmove', (e) => {
    if (state.isDraggingSplit && e.touches.length) updateSplit(e.touches[0].clientX);
  }, { passive: true });
  window.addEventListener('touchend', () => { state.isDraggingSplit = false; });
}

function downloadSnapshotPNG() {
  const c = document.getElementById('canvasOverlay');
  if (!c) return;
  const link = document.createElement('a');
  link.download = `RAMM_WasteDet95_ITERA_${Date.now()}.png`;
  link.href = c.toDataURL('image/png');
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  document.getElementById('statusBarText').textContent = 'Snapshot PNG berhasil disimpan!';
}

function exportDetectionsCSV() {
  if (!state.lastDetections.length) {
    showSystemMessage('Ekspor CSV', 'Belum ada objek botol plastik yang terdeteksi untuk diekspor.');
    return;
  }
  const header = 'ID,Label,Metode,X,Y,Width,Height,Luas_px2,Rasio_Aspek,Skor\n';
  const rows = state.lastDetections.map((d, i) =>
    `${i + 1},"${d.label}","${d.method}",${d.x},${d.y},${d.w},${d.h},${d.area},${d.aspect.toFixed(3)},${d.score.toFixed(4)}`
  ).join('\n');

  const blob = new Blob([header + rows], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `RAMM_WasteDet95_Detections_${Date.now()}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
  document.getElementById('statusBarText').textContent = 'Data deteksi CSV berhasil diekspor!';
}


/* =========================================================================
   BENCHMARK EVALUASI EKSPERIMEN (YOLOv11n & BASELINE PCD ITERA)
   ========================================================================= */
function renderBenchmarkSummary() {
  const tbody = document.getElementById('benchmarkTableBody');
  const models = (window.WasteDet && window.WasteDet.BENCHMARK_MODELS) || [];
  if (!tbody || !models.length) return;

  tbody.innerHTML = models.map((m) => {
    const isClahe = m.Model.toLowerCase().includes('clahe');
    const badge = isClahe ? ' <span class="text-[#008000] font-bold">★</span>' : '';
    return `<tr>
      <td class="font-bold">${m.Model}${badge}</td>
      <td>${parseFloat(m.Precision).toFixed(4)}</td>
      <td>${parseFloat(m.Recall).toFixed(4)}</td>
      <td class="font-bold text-[#000080]">${parseFloat(m.mAP50).toFixed(4)}</td>
      <td>${parseFloat(m.mAP50_95).toFixed(4)}</td>
      <td>${parseFloat(m.Mean_IoU).toFixed(4)}</td>
    </tr>`;
  }).join('');
}
