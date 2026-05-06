#!/bin/bash
# PolyTrack RL Training Launcher
#
# This script starts all components needed for training:
# 1. A local HTTP server to serve the game
# 2. The WebSocket bridge (browser + game)
# 3. The Python training loop

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "=== PolyTrack RL Training ==="
echo ""

# Check dependencies
echo "[1/4] Checking dependencies..."

if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 not found. Install Python 3.10+"
    exit 1
fi

if ! command -v node &> /dev/null; then
    echo "ERROR: node not found. Install Node.js 18+"
    exit 1
fi

# Install Python dependencies
echo "[2/4] Installing Python dependencies..."
pip install -r "$SCRIPT_DIR/requirements.txt" --quiet

# Install Node dependencies for bridge
echo "[3/4] Installing bridge dependencies..."
cd "$SCRIPT_DIR/bridge"
npm install --silent
cd "$PROJECT_ROOT"

# Start the game server in background
echo "[4/4] Starting components..."
echo ""

# Start HTTP server for the game
echo "  Starting game server on http://localhost:8080..."
npx http-server "$PROJECT_ROOT" -p 8080 -c-1 --silent &
GAME_PID=$!

# Give the server a moment to start
sleep 2

# Start the WebSocket bridge
echo "  Starting WebSocket bridge on ws://localhost:8765..."
GAME_URL="http://localhost:8080" node "$SCRIPT_DIR/bridge/ws_bridge.js" &
BRIDGE_PID=$!

# Wait for bridge to be ready
sleep 5

# Start training
echo ""
echo "  Starting PPO training..."
echo "  TensorBoard: tensorboard --logdir rl/logs/tensorboard"
echo "  Press Ctrl+C to stop training"
echo ""

python3 -m rl.agent.train --config "$SCRIPT_DIR/config/training_config.yaml"

# Cleanup
echo ""
echo "Cleaning up..."
kill $BRIDGE_PID 2>/dev/null || true
kill $GAME_PID 2>/dev/null || true
echo "Done."
