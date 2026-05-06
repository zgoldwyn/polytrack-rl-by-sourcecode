/**
 * Record Human Gameplay
 * 
 * Paste this into the Arc console while on Track 1.
 * Play the track normally. When you finish (or press Escape to stop recording),
 * it will download a JSON file with your run data.
 * 
 * The recording captures state + actions every frame for imitation learning.
 */

(function() {
  'use strict';

  let recording = [];
  let isRecording = false;
  let frameCount = 0;
  let lastPosition = null;

  // Track which keys are held
  const keys = { up: false, down: false, left: false, right: false };

  document.addEventListener('keydown', (e) => {
    if (e.code === 'ArrowUp' || e.code === 'KeyW') keys.up = true;
    if (e.code === 'ArrowDown' || e.code === 'KeyS') keys.down = true;
    if (e.code === 'ArrowLeft' || e.code === 'KeyA') keys.left = true;
    if (e.code === 'ArrowRight' || e.code === 'KeyD') keys.right = true;
  });

  document.addEventListener('keyup', (e) => {
    if (e.code === 'ArrowUp' || e.code === 'KeyW') keys.up = false;
    if (e.code === 'ArrowDown' || e.code === 'KeyS') keys.down = false;
    if (e.code === 'ArrowLeft' || e.code === 'KeyA') keys.left = false;
    if (e.code === 'ArrowRight' || e.code === 'KeyD') keys.right = false;
    
    // Escape to stop recording
    if (e.code === 'Escape' && isRecording) {
      stopRecording();
    }
  });

  function getObservation() {
    const car = window.__POLYTRACK_CAR__;
    if (!car) return null;

    try {
      const position = car.getPosition();
      const quaternion = car.getQuaternion();
      const speed = car.getSpeedKmh();

      let velocity = { x: 0, y: 0, z: 0 };
      if (lastPosition) {
        velocity = {
          x: (position.x - lastPosition.x) * 60,
          y: (position.y - lastPosition.y) * 60,
          z: (position.z - lastPosition.z) * 60,
        };
      }

      const wheelContact = [];
      const wheelSkid = [];
      for (let i = 0; i < 4; i++) {
        wheelContact.push(car.getWheelInContact(i) ? 1.0 : 0.0);
        wheelSkid.push(car.getWheelSkidInfo(i) || 0);
      }

      const nextCpIdx = car.getNextCheckpointIndex ? car.getNextCheckpointIndex() : 0;
      let cpDir = { x: 0, y: 0, z: 0 };
      let cpDist = 0;

      const checkpoints = window.__POLYTRACK_CHECKPOINTS__ || [];
      if (checkpoints.length > nextCpIdx) {
        const cp = checkpoints[nextCpIdx];
        const dx = cp.x - position.x;
        const dy = cp.y - position.y;
        const dz = cp.z - position.z;
        cpDist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (cpDist > 0.001) {
          cpDir = { x: dx / cpDist, y: dy / cpDist, z: dz / cpDist };
        }
      }

      lastPosition = { x: position.x, y: position.y, z: position.z };

      return {
        position: { x: position.x, y: position.y, z: position.z },
        velocity,
        quaternion: { x: quaternion.x, y: quaternion.y, z: quaternion.z, w: quaternion.w },
        speed,
        wheelContact,
        wheelSkid,
        checkpointDirection: cpDir,
        checkpointDistance: cpDist,
      };
    } catch (e) {
      return null;
    }
  }

  function recordFrame() {
    if (!isRecording) return;

    const obs = getObservation();
    if (!obs) {
      requestAnimationFrame(recordFrame);
      return;
    }

    recording.push({
      frame: frameCount,
      observation: obs,
      actions: { ...keys },
    });

    frameCount++;

    // Check if finished
    const car = window.__POLYTRACK_CAR__;
    if (car && car.hasFinished && car.hasFinished()) {
      console.log('[Record] 🏁 Track finished! Stopping recording.');
      stopRecording();
      return;
    }

    requestAnimationFrame(recordFrame);
  }

  function startRecording() {
    recording = [];
    frameCount = 0;
    lastPosition = null;
    isRecording = true;
    console.log('[Record] 🔴 Recording started! Play the track. Press Escape to stop early.');
    requestAnimationFrame(recordFrame);
  }

  function stopRecording() {
    isRecording = false;
    console.log(`[Record] ⏹️ Recording stopped. ${recording.length} frames captured.`);
    downloadRecording();
  }

  function downloadRecording() {
    const data = JSON.stringify(recording, null, 2);
    const blob = new Blob([data], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `polytrack_run_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    console.log(`[Record] 💾 Downloaded ${recording.length} frames as ${a.download}`);
    console.log('[Record] Place the file in rl/data/ and run the imitation learning script.');
  }

  // Create UI
  const btn = document.createElement('button');
  btn.textContent = '🔴 Start Recording';
  btn.style.cssText = `
    position: fixed; top: 10px; left: 10px;
    background: #222; color: #fff; border: 2px solid #f44;
    padding: 10px 20px; font: 14px monospace; cursor: pointer;
    z-index: 99999; border-radius: 6px;
  `;
  btn.onclick = () => {
    if (!isRecording) {
      btn.textContent = '⏹️ Stop Recording';
      btn.style.borderColor = '#0f0';
      startRecording();
    } else {
      stopRecording();
      btn.textContent = '🔴 Start Recording';
      btn.style.borderColor = '#f44';
    }
  };
  document.body.appendChild(btn);

  console.log('[Record] Ready. Click the button or call startRecording() to begin.');
  window.__START_RECORDING__ = startRecording;
  window.__STOP_RECORDING__ = stopRecording;
})();
