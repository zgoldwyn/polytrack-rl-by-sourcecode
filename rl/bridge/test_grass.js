/**
 * Grass Detection Test Script
 * 
 * Paste this into the browser console while on the game.
 * It will run the grass detection every 500ms and show results
 * in a visual overlay so you can verify it works.
 * 
 * Drive onto the grass to confirm it triggers.
 */

(function() {
  const OOB_HSV_LOW = { h: 55, s: 40, v: 80 };
  const OOB_HSV_HIGH = { h: 90, s: 150, v: 180 };
  const OOB_THRESHOLD = 0.85;

  function rgbToHsv(r, g, b) {
    r /= 255; g /= 255; b /= 255;
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    const d = max - min;
    const v = max;
    const s = max === 0 ? 0 : d / max;
    let h = 0;
    if (d !== 0) {
      if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) / 6;
      else if (max === g) h = ((b - r) / d + 2) / 6;
      else h = ((r - g) / d + 4) / 6;
    }
    return { h: h * 180, s: s * 255, v: v * 255 };
  }

  const _oobCanvas = document.createElement('canvas');
  const _oobCtx = _oobCanvas.getContext('2d', { willReadFrequently: true });

  function checkGrass() {
    const gameCanvas = document.getElementById('screen');
    if (!gameCanvas) return { onGrass: false, ratio: 0, error: 'No canvas', canvasW: 0, canvasH: 0 };

    const srcW = gameCanvas.width;
    const srcH = gameCanvas.height;
    
    // Sample the bottom half of the screen at reduced resolution
    const w = 128;
    const h = 64;
    _oobCanvas.width = w;
    _oobCanvas.height = h;

    // Draw bottom half: source is (0, srcH/2) to (srcW, srcH) → dest is full canvas
    _oobCtx.drawImage(gameCanvas, 0, Math.floor(srcH / 2), srcW, Math.floor(srcH / 2), 0, 0, w, h);

    const imageData = _oobCtx.getImageData(0, 0, w, h);
    const data = imageData.data;

    let greenPixels = 0;
    let sampledCount = 0;

    // Sample every 4th pixel (stride of 16 bytes in RGBA)
    for (let i = 0; i < data.length; i += 16) {
      const r = data[i], g = data[i+1], b = data[i+2];
      const hsv = rgbToHsv(r, g, b);

      if (hsv.h >= OOB_HSV_LOW.h && hsv.h <= OOB_HSV_HIGH.h &&
          hsv.s >= OOB_HSV_LOW.s && hsv.s <= OOB_HSV_HIGH.s &&
          hsv.v >= OOB_HSV_LOW.v && hsv.v <= OOB_HSV_HIGH.v) {
        greenPixels++;
      }
      sampledCount++;
    }

    const ratio = greenPixels / sampledCount;
    return { onGrass: ratio >= OOB_THRESHOLD, ratio, greenPixels, sampledCount, canvasW: srcW, canvasH: srcH };
  }

  // Create visual overlay
  const overlay = document.createElement('div');
  overlay.style.cssText = `
    position: fixed; bottom: 10px; left: 10px;
    background: rgba(0,0,0,0.85); color: #fff;
    font: 14px monospace; padding: 12px 16px;
    border-radius: 6px; z-index: 99999;
    pointer-events: none; min-width: 250px;
  `;
  document.body.appendChild(overlay);

  // Show the sampled image
  _oobCanvas.style.cssText = `
    position: fixed; bottom: 80px; left: 10px;
    border: 2px solid #fff; z-index: 99999;
    width: 320px; height: 160px; image-rendering: pixelated;
    pointer-events: none;
  `;
  document.body.appendChild(_oobCanvas);

  // Run test loop
  const interval = setInterval(() => {
    const result = checkGrass();
    const pct = (result.ratio * 100).toFixed(1);
    const status = result.onGrass ? '🟢 ON GRASS' : '⬜ ON TRACK';
    const color = result.onGrass ? '#f44' : '#0f0';
    
    overlay.innerHTML = `
      <div style="font-size:16px;color:${color};font-weight:bold">${status}</div>
      <div>Green ratio: <span style="color:${color}">${pct}%</span> (threshold: 85%)</div>
      <div>Pixels: ${result.greenPixels}/${result.sampledCount} match HSV range</div>
      <div style="margin-top:4px;font-size:11px;color:#aaa">Canvas size: ${result.canvasW}x${result.canvasH}</div>
      <div style="font-size:11px;color:#888">
        HSV range: H[${OOB_HSV_LOW.h}-${OOB_HSV_HIGH.h}] S[${OOB_HSV_LOW.s}-${OOB_HSV_HIGH.s}] V[${OOB_HSV_LOW.v}-${OOB_HSV_HIGH.v}]
      </div>
    `;
  }, 500);

  // Stop with: window.__STOP_GRASS_TEST__()
  window.__STOP_GRASS_TEST__ = () => {
    clearInterval(interval);
    overlay.remove();
    _oobCanvas.remove();
    console.log('[Test] Grass detection test stopped');
  };

  console.log('[Test] Grass detection test running. Drive onto grass to verify.');
  console.log('[Test] Call window.__STOP_GRASS_TEST__() to stop.');
})();
