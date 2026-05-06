/**
 * Relay Server
 * 
 * A minimal WebSocket relay that connects:
 *   Python (client on port 8765) <--> Browser inject.js (client on port 8766)
 * 
 * Messages from Python get forwarded to the browser, and vice versa.
 * The relay filters out internal messages (like browser_ready) so Python
 * only receives actual responses to its commands.
 * 
 * Usage: node relay.js
 */

const WebSocket = require('ws');

const PYTHON_PORT = 8765;   // Python connects here
const BROWSER_PORT = 8766;  // Browser inject.js connects here

let browserSocket = null;
let pythonSocket = null;
let messageQueue = []; // Queue messages if browser isn't connected yet

// Server for the browser (inject.js connects here)
const browserServer = new WebSocket.Server({ port: BROWSER_PORT });
console.log(`[Relay] Browser WebSocket listening on ws://localhost:${BROWSER_PORT}`);

browserServer.on('connection', (ws) => {
  console.log('[Relay] Browser connected');
  browserSocket = ws;

  // Flush any queued messages from Python
  while (messageQueue.length > 0) {
    const msg = messageQueue.shift();
    browserSocket.send(msg);
  }

  ws.on('message', (data) => {
    const msgStr = data.toString();
    
    // Filter out internal browser messages — don't forward to Python
    try {
      const parsed = JSON.parse(msgStr);
      if (parsed.type === 'browser_ready') {
        console.log('[Relay] Browser reports ready');
        return; // Don't forward this to Python
      }
    } catch (e) {
      // Not JSON, forward anyway
    }

    // Forward browser responses to Python
    if (pythonSocket && pythonSocket.readyState === WebSocket.OPEN) {
      pythonSocket.send(msgStr);
    }
  });

  ws.on('close', () => {
    console.log('[Relay] Browser disconnected');
    browserSocket = null;
  });
});

// Server for Python (training loop connects here)
const pythonServer = new WebSocket.Server({ port: PYTHON_PORT });
console.log(`[Relay] Python WebSocket listening on ws://localhost:${PYTHON_PORT}`);

pythonServer.on('connection', (ws) => {
  console.log('[Relay] Python agent connected');
  pythonSocket = ws;

  ws.on('message', (data) => {
    // Forward Python messages to browser
    if (browserSocket && browserSocket.readyState === WebSocket.OPEN) {
      browserSocket.send(data.toString());
    } else {
      // Queue if browser not connected yet
      messageQueue.push(data.toString());
      console.log('[Relay] Browser not connected, queuing message...');
    }
  });

  ws.on('close', () => {
    console.log('[Relay] Python agent disconnected');
    pythonSocket = null;
  });
});

console.log('[Relay] Ready. Waiting for connections...');
console.log('[Relay]   1. Open PolyTrack in Arc at http://localhost:8080');
console.log('[Relay]   2. Start a race, then paste inject.js into the browser console');
console.log('[Relay]   3. Run: python -m rl.agent.train');

process.on('SIGINT', () => {
  console.log('\n[Relay] Shutting down...');
  browserServer.close();
  pythonServer.close();
  process.exit(0);
});
