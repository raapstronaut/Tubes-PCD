/* RAMM.py WasteDet 95 - Classical DIP Algorithms (CLAHE 8x8, Gaussian, HSV, Morphology, 8-Connected BFS, Sobel) */
/* =========================================================================
   CLASSICAL DIP ALGORITHMS (FROM-SCRATCH: CLAHE 8x8, GAUSSIAN, HSV, MORPH, BFS)
   ========================================================================= */

// True 8x8 Tile CLAHE with Clip Limit Redistribution & Bilinear Interpolation
function applyTrueCLAHE(YArr, w, h, clipLimit) {
  const gx = 8, gy = 8;
  const tileW = w / gx, tileH = h / gy;
  const cdfs = new Array(gy);

  for (let ty = 0; ty < gy; ty++) {
    cdfs[ty] = new Array(gx);
    const y0 = Math.floor(ty * tileH);
    const y1 = (ty === gy - 1) ? h : Math.floor((ty + 1) * tileH);
    for (let tx = 0; tx < gx; tx++) {
      const x0 = Math.floor(tx * tileW);
      const x1 = (tx === gx - 1) ? w : Math.floor((tx + 1) * tileW);

      const hist = new Uint32Array(256);
      let count = 0;
      for (let y = y0; y < y1; y++) {
        const row = y * w;
        for (let x = x0; x < x1; x++) {
          hist[Math.round(YArr[row + x])]++;
          count++;
        }
      }

      const limit = Math.max(1, Math.floor(clipLimit * (count / 256)));
      let excess = 0;
      for (let b = 0; b < 256; b++) {
        if (hist[b] > limit) {
          excess += hist[b] - limit;
          hist[b] = limit;
        }
      }
      const inc = Math.floor(excess / 256);
      let rem = excess - inc * 256;
      for (let b = 0; b < 256; b++) {
        hist[b] += inc;
        if (rem > 0) { hist[b]++; rem--; }
      }

      const lut = new Float32Array(256);
      let cum = 0;
      const scale = 255.0 / Math.max(1, count);
      for (let b = 0; b < 256; b++) {
        cum += hist[b];
        lut[b] = clamp(cum * scale);
      }
      cdfs[ty][tx] = lut;
    }
  }

  const outY = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const fy = (y + 0.5) / tileH - 0.5;
    const ty0 = Math.max(0, Math.min(gy - 1, Math.floor(fy)));
    const ty1 = Math.min(gy - 1, ty0 + 1);
    const wy = Math.max(0, Math.min(1, fy - ty0));
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const fx = (x + 0.5) / tileW - 0.5;
      const tx0 = Math.max(0, Math.min(gx - 1, Math.floor(fx)));
      const tx1 = Math.min(gx - 1, tx0 + 1);
      const wx = Math.max(0, Math.min(1, fx - tx0));
      const bin = Math.round(YArr[row + x]);
      const top = cdfs[ty0][tx0][bin] * (1 - wx) + cdfs[ty0][tx1][bin] * wx;
      const bot = cdfs[ty1][tx0][bin] * (1 - wx) + cdfs[ty1][tx1][bin] * wx;
      outY[row + x] = top * (1 - wy) + bot * wy;
    }
  }
  return outY;
}

// Separable Gaussian Blur on RGBA ImageData
function applySeparableGaussianRGB(srcData, w, h, radius) {
  if (radius <= 0) return new Uint8ClampedArray(srcData);
  const sigma = Math.max(0.7, radius * 0.85);
  const size = radius * 2 + 1;
  const kernel = new Float32Array(size);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < size; i++) kernel[i] /= sum;

  const temp = new Float32Array(w * h * 3);
  const dst = new Uint8ClampedArray(w * h * 4);

  // Horizontal
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -radius; k <= radius; k++) {
        const nx = x + k < 0 ? 0 : (x + k >= w ? w - 1 : x + k);
        const idx = (y * w + nx) * 4;
        const kw = kernel[k + radius];
        r += srcData[idx] * kw;
        g += srcData[idx + 1] * kw;
        b += srcData[idx + 2] * kw;
      }
      const tIdx = (y * w + x) * 3;
      temp[tIdx] = r; temp[tIdx + 1] = g; temp[tIdx + 2] = b;
    }
  }

  // Vertical
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -radius; k <= radius; k++) {
        const ny = y + k < 0 ? 0 : (y + k >= h ? h - 1 : y + k);
        const tIdx = (ny * w + x) * 3;
        const kw = kernel[k + radius];
        r += temp[tIdx] * kw;
        g += temp[tIdx + 1] * kw;
        b += temp[tIdx + 2] * kw;
      }
      const dIdx = (y * w + x) * 4;
      dst[dIdx] = clamp(r);
      dst[dIdx + 1] = clamp(g);
      dst[dIdx + 2] = clamp(b);
      dst[dIdx + 3] = 255;
    }
  }
  return dst;
}

// Preprocessing: CLAHE on Y + Separable Gaussian
function preprocessImage(srcImgData, opts) {
  const w = srcImgData.width, h = srcImgData.height;
  const total = w * h;
  const src = srcImgData.data;
  const YBefore = new Float32Array(total);
  const YAfter = new Float32Array(total);
  const Cb = new Float32Array(total);
  const Cr = new Float32Array(total);

  for (let i = 0; i < total; i++) {
    const idx = i * 4;
    const r = src[idx], g = src[idx + 1], b = src[idx + 2];
    YBefore[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    Cb[i] = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    Cr[i] = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  }

  if (!opts.usePreproc) {
    YAfter.set(YBefore);
    return { data: new Uint8ClampedArray(src), YBefore, YAfter };
  }

  const YClahe = opts.clahe > 1.01 ? applyTrueCLAHE(YBefore, w, h, opts.clahe) : YBefore;
  const rgbClahe = new Uint8ClampedArray(total * 4);
  for (let i = 0; i < total; i++) {
    const yv = YClahe[i], cb = Cb[i], cr = Cr[i];
    const idx = i * 4;
    rgbClahe[idx] = clamp(yv + 1.402 * (cr - 128));
    rgbClahe[idx + 1] = clamp(yv - 0.344136 * (cb - 128) - 0.714136 * (cr - 128));
    rgbClahe[idx + 2] = clamp(yv + 1.772 * (cb - 128));
    rgbClahe[idx + 3] = 255;
  }

  const finalRGB = opts.gaussRadius > 0 ? applySeparableGaussianRGB(rgbClahe, w, h, opts.gaussRadius) : rgbClahe;
  for (let i = 0; i < total; i++) {
    const idx = i * 4;
    YAfter[i] = 0.299 * finalRGB[idx] + 0.587 * finalRGB[idx + 1] + 0.114 * finalRGB[idx + 2];
  }
  return { data: finalRGB, YBefore, YAfter };
}

// HSV Color Segmentation with Campus Grass & Paving Suppression
function segmentHSVMask(rgbData, w, h, opts) {
  const total = w * h;
  const mask = new Uint8Array(total);
  if (!opts.useColorSeg) {
    mask.fill(255);
    return mask;
  }

  const grassFactor = opts.grassSup / 100.0; // 0..1
  const vThresh = opts.vThresh;
  const sThresh = opts.sThresh;

  for (let i = 0; i < total; i++) {
    const idx = i * 4;
    const r = rgbData[idx] / 255;
    const g = rgbData[idx + 1] / 255;
    const b = rgbData[idx + 2] / 255;

    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const delta = max - min;

    let hue = 0;
    if (delta > 0.0001) {
      if (max === r) hue = 60 * (((g - b) / delta) % 6);
      else if (max === g) hue = 60 * (((b - r) / delta) + 2);
      else hue = 60 * (((r - g) / delta) + 4);
      if (hue < 0) hue += 360;
    }
    const sat = max === 0 ? 0 : (delta / max) * 255;
    const val = max * 255;

    // Suppress campus grass green hues (~65 - 165 deg)
    const isGrass = grassFactor > 0.05 && hue >= 65 && hue <= 165 && sat > (70 - grassFactor * 45) && val < (210 + (1 - grassFactor) * 40);
    if (isGrass) continue;

    // Detect bright clear PET specular reflections OR vivid plastic bottle labels (blue/cyan/red/orange)
    const isBrightPlastic = val >= vThresh && sat <= 125;
    const isLabelColor = sat >= sThresh && val >= 55 && (hue < 62 || hue > 168);

    if (isBrightPlastic || isLabelColor) {
      mask[i] = 255;
    }
  }
  return mask;
}

// Separable Binary Erosion & Dilation (Supports 3x3, 5x5, 7x7)
function binaryMorphOp(src, w, h, kSize, isDilate) {
  const r = Math.floor(kSize / 2);
  const temp = new Uint8Array(w * h);
  const dst = new Uint8Array(w * h);

  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let hit = isDilate ? 0 : 255;
      for (let k = -r; k <= r; k++) {
        const nx = x + k;
        const v = (nx >= 0 && nx < w) ? src[row + nx] : 0;
        if (isDilate) { if (v) { hit = 255; break; } }
        else { if (!v) { hit = 0; break; } }
      }
      temp[row + x] = hit;
    }
  }

  // Vertical pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let hit = isDilate ? 0 : 255;
      for (let k = -r; k <= r; k++) {
        const ny = y + k;
        const v = (ny >= 0 && ny < h) ? temp[ny * w + x] : 0;
        if (isDilate) { if (v) { hit = 255; break; } }
        else { if (!v) { hit = 0; break; } }
      }
      dst[row + x] = hit;
    }
  }
  return dst;
}

function applyMorphology(rawMask, w, h, opts) {
  if (!opts.useMorph) return new Uint8Array(rawMask);
  let m = new Uint8Array(rawMask);
  // Opening (Erode -> Dilate)
  for (let i = 0; i < opts.openIter; i++) {
    m = binaryMorphOp(m, w, h, opts.kernelSize, false);
    m = binaryMorphOp(m, w, h, opts.kernelSize, true);
  }
  // Closing (Dilate -> Erode)
  for (let i = 0; i < opts.closeIter; i++) {
    m = binaryMorphOp(m, w, h, opts.kernelSize, true);
    m = binaryMorphOp(m, w, h, opts.kernelSize, false);
  }
  return m;
}

// 8-Connected Component Labeling (BFS) & Boundary Contour Extraction
function extractContoursBFS(mask, w, h, opts, roiBox = null) {
  const xStart = roiBox ? Math.max(0, Math.floor(roiBox.x)) : 0;
  const yStart = roiBox ? Math.max(0, Math.floor(roiBox.y)) : 0;
  const xEnd = roiBox ? Math.min(w, Math.ceil(roiBox.x + roiBox.w)) : w;
  const yEnd = roiBox ? Math.min(h, Math.ceil(roiBox.y + roiBox.h)) : h;

  const visited = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  const valid = [];
  const rejected = [];
  const maxArea = (opts.maxAreaPct / 100.0) * (w * h);

  const dx8 = [-1, 0, 1, -1, 1, -1, 0, 1];
  const dy8 = [-1, -1, -1, 0, 0, 1, 1, 1];

  for (let y = yStart; y < yEnd; y++) {
    for (let x = xStart; x < xEnd; x++) {
      const startIdx = y * w + x;
      if (!mask[startIdx] || visited[startIdx]) continue;

      let head = 0, tail = 0;
      queue[tail++] = startIdx;
      visited[startIdx] = 1;

      let minX = x, maxX = x, minY = y, maxY = y;
      let area = 0;
      const boundary = [];

      while (head < tail) {
        const idx = queue[head++];
        const cx = idx % w;
        const cy = (idx - cx) / w;
        area++;

        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        let isBoundary = false;
        for (let d = 0; d < 8; d++) {
          const nx = cx + dx8[d];
          const ny = cy + dy8[d];
          if (nx < xStart || nx >= xEnd || ny < yStart || ny >= yEnd) {
            isBoundary = true;
            continue;
          }
          const nIdx = ny * w + nx;
          if (!mask[nIdx]) {
            isBoundary = true;
          } else if (!visited[nIdx]) {
            visited[nIdx] = 1;
            queue[tail++] = nIdx;
          }
        }
        if (isBoundary) boundary.push(idx);
      }

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const aspect = bw / Math.max(1, bh);
      const extent = area / Math.max(1, bw * bh);

      const obj = {
        x: minX, y: minY, w: bw, h: bh,
        area,
        perimeter: boundary.length,
        aspect,
        boundary,
        label: 'Botol Plastik',
        method: 'PCD Klasik',
        score: Math.min(0.99, 0.55 + extent * 0.42)
      };

      const passGeometry = !opts.useContourFilter || (
        area >= opts.minArea &&
        area <= maxArea &&
        aspect >= 0.18 && aspect <= 5.5 &&
        extent >= 0.20
      );

      if (passGeometry) valid.push(obj);
      else if (area >= 25) rejected.push(obj);
    }
  }

  valid.sort((a, b) => b.area - a.area);
  return { valid, rejected };
}

// Sobel Edge Map for Ablation Study Card 6
function computeSobelEdgeImage(YArr, w, h) {
  const out = new ImageData(w, h);
  const d = out.data;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = -YArr[i - w - 1] + YArr[i - w + 1] - 2 * YArr[i - 1] + 2 * YArr[i + 1] - YArr[i + w - 1] + YArr[i + w + 1];
      const gy = -YArr[i - w - 1] - 2 * YArr[i - w] - YArr[i - w + 1] + YArr[i + w - 1] + 2 * YArr[i + w] + YArr[i + w + 1];
      const mag = clamp(Math.sqrt(gx * gx + gy * gy));
      const p = i * 4;
      d[p] = mag > 55 ? 0 : mag;
      d[p + 1] = mag > 55 ? 255 : mag;
      d[p + 2] = mag > 55 ? 180 : mag;
      d[p + 3] = 255;
    }
  }
  return out;
}
