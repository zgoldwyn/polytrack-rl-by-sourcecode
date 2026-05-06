/**
 * PolyTrack Game Hook
 * 
 * This script is injected into the PolyTrack game page to:
 * 1. Expose game state (position, velocity, checkpoints, etc.)
 * 2. Accept control inputs from the RL agent
 * 3. Manage episode resets
 * 
 * It hooks into the game's internal objects by patching the game loop.
 */

(function() {
  'use strict';

  // RL Agent state
  window.__RL_AGENT__ = {
    enabled: false,
    actions: { up: false, down: false, left: false, right: false },
    state: null,
    episodeActive: false,
    checkpointsReached: 0,
    lastCheckpointIndex: 0,
    lastPosition: null,
    lastDistanceToCheckpoint: Infinity,
    collisionImpulseSum: 0,
    frameCount: 0,
    trackCheckpoints: [],
    ready: false
  };

  const rl = window.__RL_AGENT__;

  /**
   * Hook into the game's car object once it's available.
   * The game stores the car in a variable accessible from the game loop.
   */
  function findGameObjects() {
    // The game's ghost data collection already exposes what we need
    // We piggyback on the existing `ghostData` and `train` globals
    if (typeof ghostData !== 'undefined' && ghostData.advancedCar) {
      rl.car = ghostData.advancedCar;
      rl.ready = true;
      console.log('[RL] Game car object found');
      return true;
    }
    return false;
  }

  /**
   * Get the current game state as an observation vector.
   */
  function getObservation() {
    if (!rl.car) return null;

    const car = rl.car;
    
    try {
      const position = car.getPosition();
      const velocity = car.getLinearVelocity();
      const quaternion = car.getQuaternion();
      const speed = car.getSpeedKmh();
      
      // Wheel information
      const wheelContact = [];
      const wheelSkid = [];
      for (let i = 0; i < 4; i++) {
        wheelContact.push(car.getWheelInContact(i) ? 1.0 : 0.0);
        wheelSkid.push(car.getWheelSkidInfo(i));
      }

      // Checkpoint information
      const nextCheckpointIdx = car.getNextCheckpointIndex 
        ? car.getNextCheckpointIndex() 
        : rl.lastCheckpointIndex;
      
      // Calculate direction and distance to next checkpoint
      let checkpointDir = { x: 0, y: 0, z: 0 };
      let checkpointDist = 0;
      
      if (rl.trackCheckpoints.length > nextCheckpointIdx) {
        const cp = rl.trackCheckpoints[nextCheckpointIdx];
        const dx = cp.x - position.x;
        const dy = cp.y - position.y;
        const dz = cp.z - position.z;
        checkpointDist = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (checkpointDist > 0.001) {
          checkpointDir = { x: dx / checkpointDist, y: dy / checkpointDist, z: dz / checkpointDist };
        }
      }

      // Collision detection
      let collisionImpulse = 0;
      if (car.getCollisionImpulses) {
        const impulses = car.getCollisionImpulses();
        for (const imp of impulses) {
          collisionImpulse += Math.abs(imp);
        }
      }

      const state = {
        position: { x: position.x, y: position.y, z: position.z },
        velocity: { x: velocity.x, y: velocity.y, z: velocity.z },
        quaternion: { x: quaternion.x, y: quaternion.y, z: quaternion.z, w: quaternion.w },
        speed: speed,
        wheelContact: wheelContact,
        wheelSkid: wheelSkid,
        nextCheckpointIndex: nextCheckpointIdx,
        checkpointDirection: checkpointDir,
        checkpointDistance: checkpointDist,
        collisionImpulse: collisionImpulse,
        hasStarted: car.hasStarted(),
        hasFinished: car.hasFinished(),
        frameCount: rl.frameCount
      };

      rl.state = state;
      rl.frameCount++;

      // Track progress
      if (nextCheckpointIdx > rl.lastCheckpointIndex) {
        rl.checkpointsReached++;
        rl.lastCheckpointIndex = nextCheckpointIdx;
      }

      rl.lastPosition = { x: position.x, y: position.y, z: position.z };
      rl.lastDistanceToCheckpoint = checkpointDist;

      return state;
    } catch (e) {
      console.error('[RL] Error getting observation:', e);
      return null;
    }
  }

  /**
   * Apply actions from the RL agent by simulating key presses.
   */
  function applyActions(actions) {
    rl.actions = actions;
    
    // Dispatch keyboard events to control the car
    const keyMap = {
      up: 'ArrowUp',
      down: 'ArrowDown', 
      left: 'ArrowLeft',
      right: 'ArrowRight'
    };

    for (const [action, key] of Object.entries(keyMap)) {
      const isPressed = actions[action];
      const event = new KeyboardEvent(isPressed ? 'keydown' : 'keyup', {
        key: key,
        code: key,
        bubbles: true
      });
      document.dispatchEvent(event);
    }
  }

  /**
   * Reset the episode by triggering a race restart.
   */
  function resetEpisode() {
    rl.checkpointsReached = 0;
    rl.lastCheckpointIndex = 0;
    rl.lastPosition = null;
    rl.lastDistanceToCheckpoint = Infinity;
    rl.collisionImpulseSum = 0;
    rl.frameCount = 0;
    rl.episodeActive = true;

    // Simulate pressing 'R' to restart the race
    const keyDown = new KeyboardEvent('keydown', {
      key: 'r',
      code: 'KeyR',
      bubbles: true
    });
    const keyUp = new KeyboardEvent('keyup', {
      key: 'r',
      code: 'KeyR',
      bubbles: true
    });
    document.dispatchEvent(keyDown);
    setTimeout(() => document.dispatchEvent(keyUp), 50);
  }

  /**
   * Extract checkpoint positions from the track data.
   * This is called once when the track loads.
   */
  function extractCheckpoints() {
    // Try to find checkpoint data from the game's internal state
    // The game stores checkpoints as part of the track
    const checkpoints = [];
    
    // Look for checkpoint elements in the scene
    // This will be populated once we can access the game's scene graph
    if (window.__TRACK_CHECKPOINTS__) {
      rl.trackCheckpoints = window.__TRACK_CHECKPOINTS__;
    }
    
    return checkpoints;
  }

  // ===== VISUALIZATION OVERLAY =====
  let overlayDiv = null;
  let episodeCount = 0;
  let bestReward = -Infinity;
  let currentEpisodeReward = 0;

  function createOverlay() {
    overlayDiv = document.createElement('div');
    overlayDiv.id = 'rl-overlay';
    overlayDiv.style.cssText = `
      position: fixed;
      top: 10px;
      right: 10px;
      background: rgba(0, 0, 0, 0.8);
      color: #0f0;
      font-family: monospace;
      font-size: 12px;
      padding: 10px 14px;
      border-radius: 6px;
      z-index: 99999;
      pointer-events: none;
      min-width: 200px;
      line-height: 1.6;
      border: 1px solid rgba(0, 255, 0, 0.3);
    `;
    document.body.appendChild(overlayDiv);
  }

  function updateOverlay() {
    if (!overlayDiv) createOverlay();
    if (!rl.state) return;

    const s = rl.state;
    const speed = (s.speed || 0).toFixed(1);
    const pos = s.position || { x: 0, y: 0, z: 0 };
    const cpDist = (s.checkpointDistance || 0).toFixed(1);
    const wheels = (s.wheelContact || [0,0,0,0]).map(w => w ? '●' : '○').join(' ');
    const actions = rl.actions;
    const actionStr = [
      actions.up ? '▲' : '△',
      actions.down ? '▼' : '▽',
      actions.left ? '◀' : '◁',
      actions.right ? '▶' : '▷'
    ].join(' ');

    overlayDiv.innerHTML = `
      <div style="color: #0ff; font-size: 13px; margin-bottom: 4px; font-weight: bold;">🤖 RL AGENT</div>
      <div>Episode: <span style="color: #ff0">${episodeCount}</span></div>
      <div>Frame: ${rl.frameCount}</div>
      <div>Speed: <span style="color: #0ff">${speed}</span> km/h</div>
      <div>Checkpoint: ${rl.lastCheckpointIndex} | Dist: ${cpDist}</div>
      <div>Wheels: ${wheels}</div>
      <div>Actions: ${actionStr}</div>
      <div>Reward: <span style="color: ${currentEpisodeReward >= 0 ? '#0f0' : '#f44'}">${currentEpisodeReward.toFixed(1)}</span></div>
      <div>Best: <span style="color: #ff0">${bestReward === -Infinity ? '—' : bestReward.toFixed(1)}</span></div>
      <div style="margin-top: 4px; font-size: 10px; color: #888;">Pos: ${pos.x.toFixed(1)}, ${pos.y.toFixed(1)}, ${pos.z.toFixed(1)}</div>
    `;
  }

  // Update overlay every 3 frames for performance
  setInterval(updateOverlay, 50);

  // Expose API for the WebSocket bridge
  window.__RL_API__ = {
    getObservation: getObservation,
    applyActions: applyActions,
    resetEpisode: () => {
      episodeCount++;
      if (currentEpisodeReward > bestReward) {
        bestReward = currentEpisodeReward;
      }
      currentEpisodeReward = 0;
      resetEpisode();
    },
    isReady: () => rl.ready,
    getState: () => rl.state,
    setCheckpoints: (checkpoints) => { rl.trackCheckpoints = checkpoints; },
    addReward: (r) => { currentEpisodeReward += r; },
    getEpisodeInfo: () => ({
      checkpointsReached: rl.checkpointsReached,
      frameCount: rl.frameCount,
      finished: rl.car ? rl.car.hasFinished() : false,
      started: rl.car ? rl.car.hasStarted() : false,
      episodeCount: episodeCount,
      bestReward: bestReward
    })
  };

  // Poll for game objects until found
  const pollInterval = setInterval(() => {
    if (findGameObjects()) {
      clearInterval(pollInterval);
      extractCheckpoints();
      console.log('[RL] Game hook initialized successfully');
    }
  }, 500);

  console.log('[RL] Game hook script loaded, waiting for game objects...');
})();
