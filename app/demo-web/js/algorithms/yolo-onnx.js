/* RAMM.py WasteDet 95 - Client-Side YOLOv11n ONNX Runtime Web Inference */
/* =========================================================================
   CLIENT-SIDE YOLOv11n ONNX INFERENCE PIPELINE (640x640 LETTERBOX + NMS)
   ========================================================================= */
function iouBox(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

async function runYoloOnnxInference(rgbData, w, h, confThresh, iouThresh) {
  // 1. Draw preprocessed RGB onto temporary canvas then letterbox to 640x640
  const tmpC = document.createElement('canvas');
  tmpC.width = w; tmpC.height = h;
  tmpC.getContext('2d').putImageData(new ImageData(rgbData, w, h), 0, 0);

  const scale = Math.min(640 / w, 640 / h);
  const nw = Math.round(w * scale);
  const nh = Math.round(h * scale);
  const padX = Math.floor((640 - nw) / 2);
  const padY = Math.floor((640 - nh) / 2);

  yoloCtx.fillStyle = '#727272';
  yoloCtx.fillRect(0, 0, 640, 640);
  yoloCtx.drawImage(tmpC, 0, 0, w, h, padX, padY, nw, nh);

  const lbData = yoloCtx.getImageData(0, 0, 640, 640).data;
  const tensorData = new Float32Array(3 * 640 * 640);
  const area640 = 640 * 640;

  // 2. RGB float32 [0, 1] NCHW tensor
  for (let i = 0; i < area640; i++) {
    const p = i * 4;
    tensorData[i] = lbData[p] / 255.0;
    tensorData[area640 + i] = lbData[p + 1] / 255.0;
    tensorData[2 * area640 + i] = lbData[p + 2] / 255.0;
  }

  const inputTensor = new ort.Tensor('float32', tensorData, [1, 3, 640, 640]);
  const feeds = {};
  feeds[state.onnxInputName] = inputTensor;
  const results = await state.onnxSession.run(feeds);
  const outTensor = results[state.onnxSession.outputNames[0]];
  const outData = outTensor.data;
  const dims = outTensor.dims; // [1, 4+C, 8400] OR [1, 8400, 4+C]

  const transposed = dims[1] < dims[2]; // true if [1, 4+C, 8400]
  const numChannels = transposed ? dims[1] : dims[2];
  const numBoxes = transposed ? dims[2] : dims[1];
  const numClasses = numChannels - 4;

  const rawBoxes = [];
  for (let i = 0; i < numBoxes; i++) {
    let bestScore = 0, bestClass = 0;
    for (let c = 0; c < numClasses; c++) {
      const score = transposed
        ? outData[(4 + c) * numBoxes + i]
        : outData[i * numChannels + (4 + c)];
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    if (bestScore < confThresh) continue;

    const cx = transposed ? outData[0 * numBoxes + i] : outData[i * numChannels + 0];
    const cy = transposed ? outData[1 * numBoxes + i] : outData[i * numChannels + 1];
    const bw = transposed ? outData[2 * numBoxes + i] : outData[i * numChannels + 2];
    const bh = transposed ? outData[3 * numBoxes + i] : outData[i * numChannels + 3];

    // Un-letterbox coordinates back to preview (w, h)
    const x1 = clampCoord((cx - bw / 2 - padX) / scale, 0, w - 1);
    const y1 = clampCoord((cy - bh / 2 - padY) / scale, 0, h - 1);
    const x2 = clampCoord((cx + bw / 2 - padX) / scale, 0, w - 1);
    const y2 = clampCoord((cy + bh / 2 - padY) / scale, 0, h - 1);

    rawBoxes.push({
      x: Math.round(x1),
      y: Math.round(y1),
      w: Math.max(1, Math.round(x2 - x1)),
      h: Math.max(1, Math.round(y2 - y1)),
      score: bestScore,
      classId: bestClass
    });
  }

  // Non-Maximum Suppression (NMS)
  rawBoxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of rawBoxes) {
    let overlap = false;
    for (const k of kept) {
      if (iouBox(box, k) > iouThresh) { overlap = true; break; }
    }
    if (!overlap) kept.push(box);
  }
  return kept;
}

function clampCoord(v, min, max) {
  return v < min ? min : (v > max ? max : v);
}
