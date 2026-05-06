/**
 * PolyTrack RL Injection Script
 * 
 * Paste this into your browser console (or load as a userscript) while
 * PolyTrack is running on localhost:8080.
 * 
 * It starts a WebSocket server (via a local relay) that the Python
 * training loop connects to. Since browsers can't host WebSocket servers,
 * this script connects as a CLIENT to a lightweight Node relay.
 * 
 * Flow:
 *   Python <--WS--> Node Relay <--WS--> This script (in Arc)
 */

(function () {
  'use strict';

  // ===== BLOCK EXTERNAL NETWORK REQUESTS =====
  // The game tries to contact its leaderboard server which doesn't exist locally.
  // Override XMLHttpRequest to silently swallow requests to external URLs.
  const OriginalXHR = window.XMLHttpRequest;
  const localPatterns = ['localhost', '127.0.0.1'];
  
  window.XMLHttpRequest = function() {
    const xhr = new OriginalXHR();
    const originalOpen = xhr.open.bind(xhr);
    let isBlocked = false;
    
    xhr.open = function(method, url, ...args) {
      // Block any request that's not to localhost
      if (typeof url === 'string' && !localPatterns.some(p => url.includes(p))) {
        isBlocked = true;
        return;
      }
      return originalOpen(method, url, ...args);
    };
    
    const originalSend = xhr.send.bind(xhr);
    xhr.send = function(...args) {
      if (isBlocked) {
        // Simulate a failed request silently
        setTimeout(() => {
          Object.defineProperty(xhr, 'readyState', { value: 4, writable: true });
          Object.defineProperty(xhr, 'status', { value: 0, writable: true });
          if (xhr.onreadystatechange) xhr.onreadystatechange();
        }, 10);
        return;
      }
      return originalSend(...args);
    };
    
    return xhr;
  };
  window.XMLHttpRequest.prototype = OriginalXHR.prototype;

  // ===== GRASS DETECTION VIA HSV PIXEL SAMPLING =====
  // HSV ranges from OpenCV (H: 0-180, S: 0-255, V: 0-255)
  const OOB_HSV_LOW = { h: 55, s: 40, v: 80 };
  const OOB_HSV_HIGH = { h: 90, s: 150, v: 180 };
  const OOB_THRESHOLD = 0.75; // 75% of bottom half is green = out of bounds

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

  // Offscreen canvas for pixel reading
  const _oobCanvas = document.createElement('canvas');
  const _oobCtx = _oobCanvas.getContext('2d', { willReadFrequently: true });

  function isOnGrass() {
    const gameCanvas = document.getElementById('screen');
    if (!gameCanvas) return false;

    // Draw game canvas to offscreen 2D canvas for pixel access
    const w = 64; // Downsample for speed
    const h = 32; // Only need bottom half
    _oobCanvas.width = w;
    _oobCanvas.height = h;
    
    // Draw only the bottom half of the game canvas
    const srcH = gameCanvas.height;
    const srcW = gameCanvas.width;
    _oobCtx.drawImage(gameCanvas, 0, srcH / 2, srcW, srcH / 2, 0, 0, w, h);
    
    const imageData = _oobCtx.getImageData(0, 0, w, h);
    const data = imageData.data;
    
    let greenPixels = 0;
    const totalPixels = w * h;

    for (let i = 0; i < data.length; i += 16) { // Sample every 4th pixel for speed
      const r = data[i], g = data[i+1], b = data[i+2];
      const hsv = rgbToHsv(r, g, b);
      
      if (hsv.h >= OOB_HSV_LOW.h && hsv.h <= OOB_HSV_HIGH.h &&
          hsv.s >= OOB_HSV_LOW.s && hsv.s <= OOB_HSV_HIGH.s &&
          hsv.v >= OOB_HSV_LOW.v && hsv.v <= OOB_HSV_HIGH.v) {
        greenPixels++;
      }
    }

    const sampledCount = Math.floor(data.length / 16);
    return (greenPixels / sampledCount) >= OOB_THRESHOLD;
  }

  const RELAY_URL = 'ws://localhost:8766'; // Connect to the relay server
  let ws = null;
  let reconnectTimer = null;

  // RL state tracking
  const rl = {
    car: null,
    ready: false,
    actions: { up: false, down: false, left: false, right: false },
    frameCount: 0,
    lastCheckpointIndex: 0,
    checkpointsReached: 0,
    lastDistanceToCheckpoint: Infinity,
    trackCheckpoints: [],
    episodeCount: 0,
    currentReward: 0,
    bestReward: -Infinity,
    lastPosition: null,
    stuckFrames: 0,
  };
  window.__RL_AGENT__ = rl; // Expose for debugging

  // ===== FIND GAME CAR =====
  // The game stores the player car in a private WeakMap that's not directly accessible.
  // However, the speedometer's update() receives the car object every frame.
  // We intercept it by patching the global `carSpeed` setter or by watching
  // for ghostData.advancedCar which gets set from the car's audio update loop.
  //
  // Simplest approach: the game sets `ghostData.advancedCar` to the player car's
  // inner physics object every frame once audio is running. We just need the car
  // to have started (press up arrow once).
  //
  // Alternative: We monkey-patch to capture the car from the speedometer update.

  let carCaptured = false;

  // Method 1: Intercept via Object.defineProperty on carSpeed
  // The speedometer sets `carSpeed = speed` every frame when the car is active.
  // We can't easily get the car object from this though.
  
  // Method 2: Poll window.__POLYTRACK_CAR__ (set by patched game bundle)
  function findCar() {
    if (window.__POLYTRACK_CAR__ && window.__POLYTRACK_CAR__.getPosition) {
      rl.car = window.__POLYTRACK_CAR__;
      rl.ready = true;
      return true;
    }
    return false;
  }

  // Auto-start: tap accelerator to make the car move, which triggers the audio
  // loop that sets ghostData.advancedCar
  let startAttempts = 0;
  const carPoll = setInterval(() => {
    if (findCar()) {
      clearInterval(carPoll);
      console.log('[RL] ✓ Car found! Connecting to relay...');
      // Load checkpoint positions
      if (window.__POLYTRACK_CHECKPOINTS__ && window.__POLYTRACK_CHECKPOINTS__.length > 0) {
        rl.trackCheckpoints = window.__POLYTRACK_CHECKPOINTS__;
        console.log('[RL] ✓ Loaded', rl.trackCheckpoints.length, 'checkpoints:', rl.trackCheckpoints);
      } else {
        console.warn('[RL] No checkpoints found on window.__POLYTRACK_CHECKPOINTS__');
      }
      connect();
    } else {
      startAttempts++;
      if (startAttempts === 3) {
        // Tap up arrow to start the race and trigger audio loop
        console.log('[RL] Tapping accelerator to activate car...');
        const down = new KeyboardEvent('keydown', { key: 'ArrowUp', code: 'ArrowUp', keyCode: 38, bubbles: true });
        const up = new KeyboardEvent('keyup', { key: 'ArrowUp', code: 'ArrowUp', keyCode: 38, bubbles: true });
        document.dispatchEvent(down);
        setTimeout(() => document.dispatchEvent(up), 200);
      }
      if (startAttempts % 10 === 0) {
        console.log(`[RL] Still looking for car... (attempt ${startAttempts}). Make sure you're in a race.`);
      }
    }
  }, 500);

  // ===== OBSERVATION =====
  function getObservation() {
    // Always re-fetch the car reference in case it was recreated after a reset
    if (window.__POLYTRACK_CAR__) {
      rl.car = window.__POLYTRACK_CAR__;
    }
    if (!rl.car) return null;
    const car = rl.car;

    try {
      const position = car.getPosition();
      const quaternion = car.getQuaternion();
      const speed = car.getSpeedKmh();

      // Compute velocity from position delta (getLinearVelocity is private)
      let velocity = { x: 0, y: 0, z: 0 };
      if (rl.lastPosition) {
        velocity = {
          x: (position.x - rl.lastPosition.x) * 60, // approx velocity at 60fps
          y: (position.y - rl.lastPosition.y) * 60,
          z: (position.z - rl.lastPosition.z) * 60,
        };
      }

      // Wheel information
      const wheelContact = [];
      const wheelSkid = [];
      for (let i = 0; i < 4; i++) {
        wheelContact.push(car.getWheelInContact(i) ? 1.0 : 0.0);
        wheelSkid.push(car.getWheelSkidInfo(i) || 0);
      }

      const nextCpIdx = car.getNextCheckpointIndex ? car.getNextCheckpointIndex() : rl.lastCheckpointIndex;
      let cpDir = { x: 0, y: 0, z: 0 };
      let cpDist = 0;

      if (rl.trackCheckpoints.length > nextCpIdx) {
        const cp = rl.trackCheckpoints[nextCpIdx];
        const dx = cp.x - position.x;
        const dy = cp.y - position.y;
        const dz = cp.z - position.z;
        cpDist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (cpDist > 0.001) {
          cpDir = { x: dx / cpDist, y: dy / cpDist, z: dz / cpDist };
        }
      }

      let collisionImpulse = 0;
      if (car.getCollisionImpulses) {
        try {
          const impulses = car.getCollisionImpulses();
          for (const imp of impulses) collisionImpulse += Math.abs(imp);
        } catch (e) { /* ignore */ }
      }

      const state = {
        position: { x: position.x, y: position.y, z: position.z },
        velocity: velocity,
        quaternion: { x: quaternion.x, y: quaternion.y, z: quaternion.z, w: quaternion.w },
        speed: speed,
        wheelContact: wheelContact,
        wheelSkid: wheelSkid,
        nextCheckpointIndex: nextCpIdx,
        checkpointDirection: cpDir,
        checkpointDistance: cpDist,
        collisionImpulse: collisionImpulse,
        hasStarted: car.hasStarted(),
        hasFinished: car.hasFinished(),
        frameCount: rl.frameCount,
      };

      rl.state = state;
      rl.lastPosition = { x: position.x, y: position.y, z: position.z };

      // Track checkpoint progress
      if (nextCpIdx > rl.lastCheckpointIndex) {
        rl.checkpointsReached++;
        rl.lastCheckpointIndex = nextCpIdx;
      }

      rl.lastDistanceToCheckpoint = cpDist;
      return state;
    } catch (e) {
      // Car physics body may have been destroyed during reset — return null
      // and let the next frame pick up the new car
      console.warn('[RL] Observation error (car may be resetting):', e.message);
      return null;
    }
  }

  // ===== KEYBOARD CONTROL =====
  // Track which keys are currently "held down" by the agent
  const heldKeys = { up: false, down: false, left: false, right: false };
  const keyMap = {
    up: { key: 'ArrowUp', code: 'ArrowUp', keyCode: 38 },
    down: { key: 'ArrowDown', code: 'ArrowDown', keyCode: 40 },
    left: { key: 'ArrowLeft', code: 'ArrowLeft', keyCode: 37 },
    right: { key: 'ArrowRight', code: 'ArrowRight', keyCode: 39 },
  };

  function pressKey(action) {
    if (heldKeys[action]) return; // Already held
    heldKeys[action] = true;
    const k = keyMap[action];
    document.dispatchEvent(new KeyboardEvent('keydown', {
      key: k.key, code: k.code, keyCode: k.keyCode, bubbles: true
    }));
  }

  function releaseKey(action) {
    if (!heldKeys[action]) return; // Already released
    heldKeys[action] = false;
    const k = keyMap[action];
    document.dispatchEvent(new KeyboardEvent('keyup', {
      key: k.key, code: k.code, keyCode: k.keyCode, bubbles: true
    }));
  }

  function applyActions(actions) {
    rl.actions = actions;
    for (const [action, pressed] of Object.entries(actions)) {
      if (pressed) pressKey(action);
      else releaseKey(action);
    }
  }

  // ===== RESET =====
  function resetEpisode() {
    // Release all keys first
    for (const action of Object.keys(heldKeys)) releaseKey(action);

    rl.frameCount = 0;
    rl.lastCheckpointIndex = 0;
    rl.checkpointsReached = 0;
    rl.lastDistanceToCheckpoint = Infinity;
    rl.lastPosition = null;
    rl.stuckFrames = 0;
    rl.episodeCount++;

    if (rl.currentReward > rl.bestReward) rl.bestReward = rl.currentReward;
    rl.currentReward = 0;

    // Press Enter to restart from beginning (same as R - both trigger VehicleReset)
    document.dispatchEvent(new KeyboardEvent('keydown', {
      key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true
    }));
    setTimeout(() => {
      document.dispatchEvent(new KeyboardEvent('keyup', {
        key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true
      }));
    }, 50);
  }

  // ===== STEP (wait for next frame) =====
  // Use setTimeout instead of requestAnimationFrame to avoid throttling
  // when the tab isn't focused or during transitions
  function waitFrames(n) {
    return new Promise(resolve => {
      let count = 0;
      const interval = 1000 / 60; // ~16ms per frame at 60fps
      function tick() {
        count++;
        rl.frameCount++;
        if (count >= n) resolve();
        else setTimeout(tick, interval);
      }
      setTimeout(tick, interval);
    });
  }

  // ===== WEBSOCKET CONNECTION =====
  function connect() {
    ws = new WebSocket(RELAY_URL);

    ws.onopen = () => {
      console.log('[RL] Connected to relay');
      ws.send(JSON.stringify({ type: 'browser_ready' }));
    };

    ws.onmessage = async (event) => {
      const msg = JSON.parse(event.data);
      let response;

      switch (msg.type) {
        case 'step': {
          applyActions(msg.actions);
          await waitFrames(msg.frameSkip || 4);
          const obs = getObservation();

          // Reward calculation - tuned to encourage forward progress
          let reward = -0.05; // mild time penalty
          if (obs) {
            // Survival bonus - reward for staying alive and on track
            reward += 0.1;
            // Forward speed reward based on velocity toward checkpoint
            if (obs.velocity && obs.speed > 0.5) {
              const q = obs.quaternion;
              const fx = 2 * (q.x * q.z + q.w * q.y);
              const fy = 2 * (q.y * q.z - q.w * q.x);
              const fz = 1 - 2 * (q.x * q.x + q.y * q.y);
              const vx = obs.velocity.x;
              const vy = obs.velocity.y;
              const vz = obs.velocity.z;
              const vLen = Math.sqrt(vx*vx + vy*vy + vz*vz);
              if (vLen > 0.1) {
                const dot = (vx * fx + vy * fy + vz * fz) / vLen;
                if (dot > 0) reward += dot * obs.speed * 0.05;
                else reward -= 0.3; // small backward penalty
              }
            }

            // Progress toward checkpoint - strong signal
            if (rl.lastDistanceToCheckpoint !== Infinity && rl.lastDistanceToCheckpoint > 0) {
              const progress = rl.lastDistanceToCheckpoint - obs.checkpointDistance;
              reward += progress * 5.0; // positive when getting closer
            }

            // HUGE checkpoint bonus - faster = more reward
            if (obs.nextCheckpointIndex > rl.lastCheckpointIndex) {
              // Base 500 + time bonus (fewer frames = more reward, max 500 extra)
              const timeBonus = Math.max(0, 500 - rl.frameCount * 0.5);
              reward += 500.0 + timeBonus;
              rl.lastCheckpointIndex = obs.nextCheckpointIndex;
              rl.checkpointsReached++;
            }
            if (obs.hasFinished) {
              const finishTimeBonus = Math.max(0, 2000 - rl.frameCount * 0.5);
              reward += 2000.0 + finishTimeBonus;
            }

            // Mild collision penalty (not scary)
            if (obs.collisionImpulse > 2) reward -= Math.min(obs.collisionImpulse * 0.5, 5);

            // Stuck detection
            if (obs.speed < 25 && obs.hasStarted && rl.frameCount > 60) {
              rl.stuckFrames = (rl.stuckFrames || 0) + 1;
            } else {
              rl.stuckFrames = 0;
            }

            rl.lastDistanceToCheckpoint = obs.checkpointDistance;
            rl.currentReward += reward;
          }

          // Determine if episode should end
          let done = false;
          if (obs) {
            // Check if car is on grass via pixel color sampling
            let onGrass = false;
            try { onGrass = isOnGrass(); } catch(e) { /* ignore */ }

            done = obs.hasFinished ||          // Completed the track
                   onGrass ||                  // Drove onto the grass
                   rl.stuckFrames > 60 ||      // Stuck ~1s = popup would appear
                   rl.frameCount > 3000;        // Timeout

            // Log death reason
            if (done) {
              let reason = 'unknown';
              if (obs.hasFinished) reason = '🏁 FINISHED';
              else if (onGrass) reason = '🌿 Off track (grass)';
              else if (rl.stuckFrames > 60) reason = '🛑 Stuck (speed < 10 for 1s)';
              else if (rl.frameCount > 3000) reason = '⏱️ Timeout (3000 frames)';
              
              console.log(
                `%c[RL] Episode ${rl.episodeCount} ended: ${reason}%c | ` +
                `Reward: ${rl.currentReward.toFixed(1)} | ` +
                `Frames: ${rl.frameCount} | ` +
                `Checkpoints: ${rl.checkpointsReached} | ` +
                `Speed: ${obs.speed.toFixed(1)} km/h`,
                reason.includes('FINISHED') ? 'color: #0f0; font-weight: bold' : 'color: #f88',
                'color: inherit'
              );
            }

            // Penalty for going off track
            if (onGrass) reward -= 10.0;
          } else {
            done = true;
          }

          response = {
            type: 'step_result',
            observation: obs,
            reward,
            done,
            info: { checkpoints_reached: rl.checkpointsReached, frame_count: rl.frameCount, speed: obs?.speed || 0, finished: obs?.hasFinished || false }
          };
          break;
        }

        case 'reset': {
          resetEpisode();
          // Wait for the game to destroy old car and create new one
          await new Promise(resolve => setTimeout(resolve, 1500));
          // Retry getting observation a few times (new car may take a moment)
          let obs = null;
          for (let i = 0; i < 10; i++) {
            obs = getObservation();
            if (obs) break;
            await new Promise(resolve => setTimeout(resolve, 200));
          }
          response = { type: 'reset_result', observation: obs, info: { message: 'reset' } };
          break;
        }

        case 'ping':
          response = { type: 'pong', ready: rl.ready };
          break;

        default:
          response = { type: 'error', message: 'Unknown: ' + msg.type };
      }

      ws.send(JSON.stringify(response));
    };

    ws.onclose = () => {
      console.log('[RL] Disconnected from relay, reconnecting in 2s...');
      reconnectTimer = setTimeout(connect, 2000);
    };

    ws.onerror = (e) => {
      console.error('[RL] WebSocket error:', e);
    };
  }

  // ===== OVERLAY =====
  const overlay = document.createElement('div');
  overlay.style.cssText = `
    position: fixed; top: 10px; right: 10px;
    background: rgba(0,0,0,0.85); color: #0f0;
    font: 12px monospace; padding: 10px 14px;
    border-radius: 6px; z-index: 99999;
    pointer-events: none; min-width: 200px;
    line-height: 1.6; border: 1px solid rgba(0,255,0,0.3);
  `;
  document.body.appendChild(overlay);

  setInterval(() => {
    const a = rl.actions;
    const arrows = [a.up?'▲':'△', a.down?'▼':'▽', a.left?'◀':'◁', a.right?'▶':'▷'].join(' ');
    overlay.innerHTML = `
      <div style="color:#0ff;font-size:13px;font-weight:bold">🤖 RL AGENT</div>
      <div>Episode: <span style="color:#ff0">${rl.episodeCount}</span></div>
      <div>Frame: ${rl.frameCount}</div>
      <div>Actions: ${arrows}</div>
      <div>Reward: <span style="color:${rl.currentReward>=0?'#0f0':'#f44'}">${rl.currentReward.toFixed(1)}</span></div>
      <div>Best: <span style="color:#ff0">${rl.bestReward===-Infinity?'—':rl.bestReward.toFixed(1)}</span></div>
      <div>Checkpoints: ${rl.checkpointsReached}</div>
    `;
  }, 50);

  console.log('[RL] Injection script loaded. Waiting for car...');
})();
