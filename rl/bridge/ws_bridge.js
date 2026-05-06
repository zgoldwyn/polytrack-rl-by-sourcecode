/**
 * WebSocket Bridge Server
 * 
 * Connects the Python RL training loop to the PolyTrack game running in a browser.
 * 
 * Protocol:
 * - Python sends: { "type": "step", "actions": { "up": bool, "down": bool, "left": bool, "right": bool } }
 * - Python sends: { "type": "reset" }
 * - Python sends: { "type": "get_state" }
 * - Bridge responds: { "type": "state", "observation": {...}, "reward": float, "done": bool, "info": {...} }
 */

const { chromium } = require('playwright');
const WebSocket = require('ws');
const path = require('path');
const fs = require('fs');

const CONFIG = {
  wsPort: parseInt(process.env.WS_PORT || '8765'),
  gameUrl: process.env.GAME_URL || 'http://localhost:8080',
  headless: process.env.HEADLESS === 'true',
  frameSkip: parseInt(process.env.FRAME_SKIP || '2'),
  // Set to a CDP endpoint to connect to an existing browser (e.g. Arc)
  // Launch Arc with: /Applications/Arc.app/Contents/MacOS/Arc --remote-debugging-port=9222
  cdpEndpoint: process.env.CDP_ENDPOINT || null,
};

let browser = null;
let page = null;
let gameReady = false;

/**
 * Launch the browser and load the game.
 */
async function launchGame() {
  console.log('[Bridge] Launching browser...');

  if (CONFIG.cdpEndpoint) {
    // Connect to an existing browser (Arc, Chrome, etc.) via CDP
    console.log(`[Bridge] Connecting to existing browser at ${CONFIG.cdpEndpoint}...`);
    browser = await chromium.connectOverCDP(CONFIG.cdpEndpoint);
    const contexts = browser.contexts();
    const context = contexts.length > 0 ? contexts[0] : await browser.newContext();
    page = await context.newPage();
  } else {
    // Launch a fresh Chromium instance
    browser = await chromium.launch({
      headless: CONFIG.headless,
      args: ['--disable-web-security', '--autoplay-policy=no-user-gesture-required']
    });
    const context = await browser.newContext({
      viewport: { width: 800, height: 600 }
    });
    page = await context.newPage();
  }

  // Inject the game hook before the page loads
  const hookScript = fs.readFileSync(path.join(__dirname, 'game_hook.js'), 'utf-8');
  
  await page.addInitScript(hookScript);

  console.log(`[Bridge] Navigating to ${CONFIG.gameUrl}...`);
  await page.goto(CONFIG.gameUrl, { waitUntil: 'domcontentloaded' });

  // Wait for the game to initialize
  console.log('[Bridge] Waiting for game to initialize...');
  await page.waitForFunction(() => {
    return window.__RL_API__ && window.__RL_API__.isReady();
  }, { timeout: 60000 }).catch(() => {
    console.log('[Bridge] Warning: Game hook not ready after 60s, continuing anyway...');
  });

  gameReady = true;
  console.log('[Bridge] Game loaded and ready');
}

/**
 * Execute a step in the game environment.
 */
async function step(actions) {
  if (!page || !gameReady) {
    return { observation: null, reward: 0, done: true, info: { error: 'Game not ready' } };
  }

  const result = await page.evaluate(async (params) => {
    const { actions, frameSkip } = params;
    const api = window.__RL_API__;
    
    if (!api || !api.isReady()) {
      return { observation: null, reward: 0, done: true, info: { error: 'API not ready' } };
    }

    // Apply actions
    api.applyActions(actions);

    // Wait for frame(s) to pass
    await new Promise(resolve => {
      let frames = 0;
      function waitFrame() {
        frames++;
        if (frames >= frameSkip) {
          resolve();
        } else {
          requestAnimationFrame(waitFrame);
        }
      }
      requestAnimationFrame(waitFrame);
    });

    // Get new observation
    const observation = api.getObservation();
    const episodeInfo = api.getEpisodeInfo();

    if (!observation) {
      return { observation: null, reward: 0, done: true, info: { error: 'No observation' } };
    }

    // Calculate reward
    let reward = 0;
    const rl = window.__RL_AGENT__;

    // Time penalty (encourages faster completion)
    reward -= 0.1;

    // Speed reward (small bonus for moving)
    reward += observation.speed * 0.01;

    // Progress reward (getting closer to next checkpoint)
    if (rl.lastDistanceToCheckpoint !== Infinity && observation.checkpointDistance < rl.lastDistanceToCheckpoint) {
      reward += (rl.lastDistanceToCheckpoint - observation.checkpointDistance) * 10.0;
    }

    // Checkpoint bonus
    if (observation.nextCheckpointIndex > rl.lastCheckpointIndex) {
      reward += 100.0;
    }

    // Finish bonus
    if (observation.hasFinished) {
      reward += 1000.0;
    }

    // Collision penalty
    if (observation.collisionImpulse > 5) {
      reward -= 10.0;
    }

    // Off-track penalty (car fell below track)
    if (observation.position.y < -10) {
      reward -= 50.0;
    }

    // Airborne penalty (all wheels off ground)
    const allAirborne = observation.wheelContact.every(c => c === 0);
    if (allAirborne) {
      reward -= 0.5;
    }

    // Determine if episode is done
    const done = observation.hasFinished || 
                 observation.position.y < -20 ||  // Fell off track
                 rl.frameCount > 3000;            // Timeout

    // Feed reward to the overlay for visualization
    if (api.addReward) api.addReward(reward);

    return {
      observation: observation,
      reward: reward,
      done: done,
      info: {
        checkpoints_reached: episodeInfo.checkpointsReached,
        frame_count: episodeInfo.frameCount,
        speed: observation.speed,
        finished: observation.hasFinished
      }
    };
  }, { actions, frameSkip: CONFIG.frameSkip });

  return result;
}

/**
 * Reset the game episode.
 */
async function reset() {
  if (!page || !gameReady) {
    return { observation: null, info: { error: 'Game not ready' } };
  }

  const result = await page.evaluate(async () => {
    const api = window.__RL_API__;
    
    if (!api) {
      return { observation: null, info: { error: 'API not ready' } };
    }

    // Reset the episode
    api.resetEpisode();

    // Wait for the reset to take effect
    await new Promise(resolve => setTimeout(resolve, 500));

    // Wait for the car to be ready
    await new Promise(resolve => {
      let attempts = 0;
      function check() {
        attempts++;
        const obs = api.getObservation();
        if (obs && obs.hasStarted) {
          resolve();
        } else if (attempts > 60) {
          resolve(); // Timeout after 1 second
        } else {
          requestAnimationFrame(check);
        }
      }
      requestAnimationFrame(check);
    });

    const observation = api.getObservation();
    return {
      observation: observation,
      info: { message: 'Episode reset' }
    };
  });

  return result;
}

/**
 * Start the WebSocket server.
 */
async function startServer() {
  await launchGame();

  const wss = new WebSocket.Server({ port: CONFIG.wsPort });
  console.log(`[Bridge] WebSocket server listening on ws://localhost:${CONFIG.wsPort}`);

  wss.on('connection', (ws) => {
    console.log('[Bridge] Python agent connected');

    ws.on('message', async (data) => {
      try {
        const message = JSON.parse(data.toString());
        let response;

        switch (message.type) {
          case 'step':
            response = await step(message.actions);
            break;
          
          case 'reset':
            response = await reset();
            break;
          
          case 'get_state':
            const state = await page.evaluate(() => {
              const api = window.__RL_API__;
              return api ? api.getObservation() : null;
            });
            response = { type: 'state', observation: state };
            break;
          
          case 'ping':
            response = { type: 'pong', ready: gameReady };
            break;

          default:
            response = { type: 'error', message: `Unknown message type: ${message.type}` };
        }

        ws.send(JSON.stringify(response));
      } catch (error) {
        ws.send(JSON.stringify({ type: 'error', message: error.message }));
      }
    });

    ws.on('close', () => {
      console.log('[Bridge] Python agent disconnected');
    });
  });

  // Handle graceful shutdown
  process.on('SIGINT', async () => {
    console.log('[Bridge] Shutting down...');
    wss.close();
    if (browser) await browser.close();
    process.exit(0);
  });
}

startServer().catch(console.error);
