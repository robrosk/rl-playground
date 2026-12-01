"""Interactive browser UI for Value Iteration and its grid environments.

    python scripts/visualize_vi.py
    python scripts/visualize_vi.py --env frozen_lake_8x8 --gamma 0.99 --port 8765
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np

from rl_playground.algorithms.planning.value_iteration import ValueIteration
from rl_playground.build import make_env
from rl_playground.core.config import PlanningConfig
from rl_playground.envs.frozen_lake import FrozenLake
from rl_playground.mdp.from_env import from_env

ACTION_NAMES = {
    "frozen_lake": ["Left", "Down", "Right", "Up"],
    "frozen_lake_det": ["Left", "Down", "Right", "Up"],
    "frozen_lake_8x8": ["Left", "Down", "Right", "Up"],
    "gridworld": ["Left", "Down", "Right", "Up"],
    "cliff_walking": ["Up", "Right", "Down", "Left"],
    "cliff_walking_slippery": ["Up", "Right", "Down", "Left"],
}

SUPPORTED_ENVS = [
    ("frozen_lake", "Frozen Lake 4x4 (slippery)"),
    ("frozen_lake_det", "Frozen Lake 4x4 (deterministic)"),
    ("frozen_lake_8x8", "Frozen Lake 8x8 (slippery)"),
    ("gridworld", "GridWorld 4x4 (step -0.04)"),
    ("cliff_walking", "Cliff Walking 4x12"),
    ("cliff_walking_slippery", "Cliff Walking 4x12 (slippery)"),
]


def _grid_metadata(env, env_name: str, n_states: int):
    if isinstance(env, FrozenLake):
        rows, cols = env.n_rows, env.n_cols
        cells = [cell for row in env.desc for cell in row]
        return rows, cols, cells
    if env_name in ("cliff_walking", "cliff_walking_slippery"):
        rows, cols = 4, 12
        cells = ["F"] * (rows * cols)
        cells[3 * cols + 0] = "S"
        for c in range(1, cols - 1):
            cells[3 * cols + c] = "H"
        cells[3 * cols + (cols - 1)] = "G"
        return rows, cols, cells
    side = int(np.ceil(np.sqrt(n_states)))
    return side, side, ["F"] * n_states


class SessionState:
    def __init__(self, env_name: str = "frozen_lake", gamma: float = 0.99, tol: float = 1e-8):
        self.lock = threading.Lock()
        self.load(env_name, gamma, tol)

    def load(self, env_name: str, gamma: float, tol: float) -> dict:
        self.env_name = env_name
        self.gamma = float(gamma)
        self.tol = float(tol)
        self.env = make_env(env_name)
        self.mdp = from_env(self.env, self.gamma)
        self.cfg = PlanningConfig(gamma=self.gamma, tol=self.tol)
        self.planner = ValueIteration(self.mdp, self.cfg)
        self.rows, self.cols, self.cells = _grid_metadata(self.env, env_name, self.mdp.n_states)
        self.action_names = ACTION_NAMES.get(env_name, [str(i) for i in range(self.mdp.n_actions)])
        self.history = [{"V": self.planner.V.copy(), "delta": None}]
        self.reset_episode()
        return self.snapshot()

    def reset_episode(self) -> dict:
        obs, _ = self.env.reset()
        self.agent_state = int(obs)
        self.ep_done = False
        self.ep_steps = 0
        self.ep_return = 0.0
        self.last_event = "Episode reset at start state."
        return self.snapshot()

    def step_sweep(self, count: int = 1) -> dict:
        for _ in range(count):
            if len(self.history) > 1 and self.history[-1]["delta"] < self.tol:
                break
            delta = float(self.planner.sweep())
            self.history.append({"V": self.planner.V.copy(), "delta": delta})
            if delta < self.tol:
                break
        return self.snapshot()

    def run_to_convergence(self, max_sweeps: int = 1000) -> dict:
        return self.step_sweep(max_sweeps)

    def step_env(self, action: int | None = None) -> dict:
        if self.ep_done:
            return self.reset_episode()
        if action is None:
            pi = self._safe_policy()
            if pi is None:
                self.last_event = "Cannot auto-step: implement greedy_policy in bellman/exact.py or use manual arrows."
                return self.snapshot()
            action = int(np.argmax(pi[self.agent_state]))
        prev_state = self.agent_state
        res = self.env.step(int(action))
        self.agent_state = int(res.obs)
        self.ep_steps += 1
        self.ep_return += float(res.reward)
        self.ep_done = bool(res.done)
        act_name = self.action_names[action] if action < len(self.action_names) else str(action)
        status = " (episode ended)" if self.ep_done else ""
        self.last_event = (
            f"s={prev_state} --{act_name}--> s'={self.agent_state}, reward={res.reward:+.3f}{status}"
        )
        return self.snapshot()

    def _safe_policy(self):
        try:
            return self.planner.policy()
        except NotImplementedError:
            return None

    def snapshot(self, sweep_idx: int | None = None) -> dict:
        idx = len(self.history) - 1 if sweep_idx is None else max(0, min(sweep_idx, len(self.history) - 1))
        V = self.history[idx]["V"]
        Q = np.zeros((self.mdp.n_states, self.mdp.n_actions), dtype=float)
        for s in range(self.mdp.n_states):
            if not self.mdp.terminal[s]:
                Q[s] = self.mdp.R[s] + self.mdp.gamma * (self.mdp.P[s] @ V)
        pi = self._safe_policy() if idx == len(self.history) - 1 else None
        greedy_actions = np.argmax(pi, axis=1).tolist() if pi is not None else None
        return {
            "env_name": self.env_name,
            "envs": [{"id": eid, "label": label} for eid, label in SUPPORTED_ENVS],
            "gamma": self.gamma,
            "tol": self.tol,
            "rows": self.rows,
            "cols": self.cols,
            "cells": self.cells,
            "n_states": self.mdp.n_states,
            "n_actions": self.mdp.n_actions,
            "action_names": self.action_names,
            "terminal": self.mdp.terminal.tolist(),
            "sweep": idx,
            "max_sweep": len(self.history) - 1,
            "converged": bool(len(self.history) > 1 and self.history[-1]["delta"] < self.tol),
            "deltas": [h["delta"] for h in self.history[1:]],
            "V": V.tolist(),
            "Q": Q.tolist(),
            "greedy_actions": greedy_actions,
            "policy_available": greedy_actions is not None,
            "agent": {
                "state": self.agent_state,
                "done": self.ep_done,
                "steps": self.ep_steps,
                "return": self.ep_return,
                "last_event": self.last_event,
            },
        }

    def state_details(self, s: int, sweep_idx: int | None = None) -> dict:
        s = max(0, min(int(s), self.mdp.n_states - 1))
        idx = len(self.history) - 1 if sweep_idx is None else max(0, min(sweep_idx, len(self.history) - 1))
        V = self.history[idx]["V"]
        actions = []
        for a in range(self.mdp.n_actions):
            probs = self.mdp.P[s, a]
            nz = np.flatnonzero(probs > 1e-9)
            transitions = [{"next_state": int(ns), "prob": float(probs[ns])} for ns in nz]
            q_val = 0.0 if self.mdp.terminal[s] else float(self.mdp.R[s, a] + self.mdp.gamma * np.dot(probs, V))
            actions.append({
                "action": a,
                "name": self.action_names[a] if a < len(self.action_names) else str(a),
                "q_value": q_val,
                "expected_reward": float(self.mdp.R[s, a]),
                "transitions": transitions,
            })
        best_q = max(a["q_value"] for a in actions) if actions else 0.0
        for a in actions:
            a["is_best"] = (not self.mdp.terminal[s]) and abs(a["q_value"] - best_q) < 1e-12
        return {
            "state": s,
            "sweep": idx,
            "terminal": bool(self.mdp.terminal[s]),
            "V": float(V[s]),
            "actions": actions,
        }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Frozen Lake · Value Iteration Studio</title>
<style>
  :root {
    --ice-bg: #ebf4fa;
    --ice-surface: #ffffff;
    --ice-tint: #dcecf7;
    --frost-edge: #b7d2e4;
    --deep-abyss: #0d2538;
    --slate-ink: #476278;
    --cobalt-flow: #0066cc;
    --amber-beacon: #e87a1e;
    --hole-navy: #091e2c;
    --pine-goal: #137a4b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Avenir Next", "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif;
    background: radial-gradient(circle at 18% 12%, #f7fbff 0%, var(--ice-bg) 55%, #dfeef8 100%);
    color: var(--deep-abyss);
    min-height: 100vh;
    padding: 24px;
  }
  .shell { max-width: 1260px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; margin-bottom: 18px; border-bottom: 1px solid var(--frost-edge); padding-bottom: 14px;
  }
  h1 { margin: 0; font-size: 26px; font-weight: 700; letter-spacing: -0.02em; }
  .subtitle { margin: 4px 0 0; color: var(--slate-ink); font-size: 14px; max-width: 68ch; }
  .controls-bar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end;
    background: var(--ice-surface); border: 1px solid var(--frost-edge);
    border-radius: 12px; padding: 12px 14px; margin-bottom: 18px;
  }
  label { font-size: 12px; font-weight: 600; color: var(--slate-ink); display: flex; flex-direction: column; gap: 4px; }
  select, input[type=number] {
    background: var(--ice-bg); color: var(--deep-abyss); border: 1px solid var(--frost-edge);
    border-radius: 8px; padding: 7px 10px; font-size: 13px; font-weight: 500;
  }
  button {
    background: var(--cobalt-flow); color: #fff; border: 1px solid transparent; border-radius: 8px;
    padding: 8px 13px; font-size: 13px; font-weight: 600; cursor: pointer;
    transition: transform 0.08s ease, background 0.15s ease;
  }
  button:hover { background: #0052a3; }
  button:active { transform: translateY(1px); }
  button.secondary {
    background: var(--ice-tint); color: var(--deep-abyss); border-color: var(--frost-edge);
  }
  button.secondary:hover { background: #cde3f2; }
  button.accent { background: var(--amber-beacon); }
  button.accent:hover { background: #cf6712; }
  button.active-mode { background: var(--deep-abyss); color: #fff; }
  .workspace {
    display: grid; grid-template-columns: minmax(420px, 1.45fr) minmax(320px, 1fr);
    gap: 18px; align-items: start;
  }
  @media (max-width: 980px) { .workspace { grid-template-columns: 1fr; } }
  .lake-stage {
    background: var(--ice-surface); border: 1px solid var(--frost-edge);
    border-radius: 16px; padding: 16px;
  }
  .stage-top {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; margin-bottom: 12px;
  }
  .metrics { display: flex; gap: 18px; flex-wrap: wrap; font-size: 13px; color: var(--slate-ink); }
  .metrics strong { color: var(--deep-abyss); font-variant-numeric: tabular-nums; }
  .mode-switch { display: flex; gap: 6px; }
  .grid {
    display: grid; gap: 8px;
    background: linear-gradient(145deg, #d6eaf8, #c4dff2);
    padding: 10px; border-radius: 14px; border: 1px solid var(--frost-edge);
  }
  .tile {
    position: relative; aspect-ratio: 1 / 1; min-height: 76px;
    border-radius: 10px; overflow: hidden; cursor: pointer;
    border: 1.5px solid rgba(13, 37, 56, 0.14);
    background: #f5fbff;
    transition: transform 0.1s ease, border-color 0.1s ease;
    user-select: none;
  }
  .tile:hover { transform: scale(1.025); border-color: var(--cobalt-flow); z-index: 2; }
  .tile.selected { border: 2.5px solid var(--cobalt-flow); z-index: 3; }
  .tile.visited { box-shadow: inset 0 0 0 2px rgba(232, 122, 30, 0.45); }
  .tile.agent-here { box-shadow: inset 0 0 0 3px var(--amber-beacon); }
  .tile svg.q-svg { width: 100%; height: 100%; display: block; }
  .tile-tag {
    position: absolute; top: 4px; left: 5px; font-size: 10px; font-weight: 700;
    padding: 1px 5px; border-radius: 4px; pointer-events: none;
  }
  .tag-S { background: #dbeafe; color: #1e40af; }
  .tag-G { background: #dcfce7; color: #14532d; }
  .tag-H { background: #0f293a; color: #93c5fd; border: 1px solid #335c77; }
  .tag-F { background: rgba(255,255,255,0.75); color: var(--slate-ink); }
  .tile-center {
    position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
    background: rgba(255, 255, 255, 0.92); border: 1px solid var(--frost-edge);
    border-radius: 999px; padding: 2px 7px; font-size: 11px; font-weight: 700;
    font-variant-numeric: tabular-nums; pointer-events: none;
    box-shadow: 0 1px 3px rgba(13, 37, 56, 0.12);
  }
  .tile.hole .tile-center { background: rgba(9, 30, 44, 0.88); color: #cbd5e1; border-color: #294b63; }
  .tile.goal .tile-center { background: #ecfdf5; color: var(--pine-goal); border-color: #86efac; }
  .agent-puck {
    position: absolute; right: 6px; bottom: 6px; width: 18px; height: 18px;
    border-radius: 50%; background: var(--amber-beacon); border: 2px solid #fff;
    box-shadow: 0 2px 6px rgba(232, 122, 30, 0.65);
    animation: pulse 1.4s ease-in-out infinite;
    pointer-events: none;
  }
  @keyframes pulse {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.14); }
  }
  .slider-row {
    display: flex; align-items: center; gap: 12px; margin-top: 14px;
    font-size: 13px; font-weight: 600; color: var(--slate-ink);
  }
  input[type=range] { flex: 1; accent-color: var(--cobalt-flow); }
  .sidebar { display: flex; flex-direction: column; gap: 14px; }
  .panel {
    background: var(--ice-surface); border: 1px solid var(--frost-edge);
    border-radius: 14px; padding: 14px 16px;
  }
  .panel h2 { margin: 0 0 10px; font-size: 15px; font-weight: 700; }
  .dpad {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; max-width: 240px; margin-top: 10px;
  }
  .dpad button { padding: 8px 6px; font-size: 12px; }
  .event-log {
    margin-top: 10px; padding: 9px 11px; border-radius: 8px;
    background: var(--ice-bg); border: 1px solid var(--frost-edge);
    font-size: 13px; color: var(--deep-abyss);
  }
  .bellman-row {
    padding: 7px 9px; border-radius: 8px; margin-bottom: 6px;
    background: var(--ice-bg); border: 1px solid transparent;
    font-size: 12.5px; line-height: 1.45;
  }
  .bellman-row.best {
    background: #eff8ff; border-color: #7cc4fa;
  }
  .bellman-row strong { font-variant-numeric: tabular-nums; }
  svg.chart {
    width: 100%; height: 150px; background: var(--ice-bg);
    border-radius: 10px; border: 1px solid var(--frost-edge);
  }
  .hint { font-size: 12px; color: var(--slate-ink); margin-top: 8px; }
</style>
</head>
<body>
<div class="shell">
  <header>
    <div>
      <h1>Frozen Lake Value Iteration Studio</h1>
      <p class="subtitle">Watch Bellman optimality backups propagate across the ice, inspect all four Q(s, a) triangles per tile, and skate the lake using arrow keys or greedy steps.</p>
    </div>
  </header>

  <div class="controls-bar">
    <label>Environment
      <select id="envSelect"></select>
    </label>
    <label>Discount (&gamma;)
      <input id="gammaInput" type="number" step="0.01" min="0" max="1" value="0.99" style="width:82px" />
    </label>
    <label>Tolerance
      <input id="tolInput" type="number" step="1e-8" min="0" value="1e-8" style="width:96px" />
    </label>
    <button class="secondary" onclick="loadEnv()">Load / Reset</button>
    <button onclick="stepSweep(1)">Step 1 Sweep</button>
    <button onclick="runAll()">Converge</button>
    <button id="playBtn" class="secondary" onclick="togglePlay()">Play Sweeps</button>
  </div>

  <div class="workspace">
    <div class="lake-stage">
      <div class="stage-top">
        <div class="metrics">
          <span>Sweep: <strong id="sweepNum">0</strong></span>
          <span>&Delta;: <strong id="lastDelta">-</strong></span>
          <span>Converged: <strong id="convStatus">no</strong></span>
        </div>
        <div class="mode-switch">
          <button id="btnQMode" class="active-mode" onclick="setViewMode('q')">Q-Triangles</button>
          <button id="btnVMode" class="secondary" onclick="setViewMode('v')">V(s) Heatmap</button>
        </div>
      </div>

      <div id="grid" class="grid"></div>

      <div class="slider-row">
        <span>Sweep History</span>
        <input id="sweepSlider" type="range" min="0" max="0" value="0" oninput="previewSweep(this.value)" />
      </div>
      <div id="policyNotice" class="hint" style="display:none"></div>
    </div>

    <div class="sidebar">
      <div class="panel">
        <h2>Skate the Lake (Arrow Keys or Click)</h2>
        <div class="metrics">
          <span>State: <strong id="agentState">0</strong></span>
          <span>Steps: <strong id="agentSteps">0</strong></span>
          <span>Return: <strong id="agentReturn">0.000</strong></span>
        </div>
        <div id="dpad" class="dpad"></div>
        <div style="display:flex; gap:8px; margin-top:10px; flex-wrap:wrap;">
          <button class="accent" onclick="stepEnv(null)">Step Greedy Policy</button>
          <button class="secondary" onclick="resetEnv()">Reset Episode</button>
        </div>
        <div id="lastEvent" class="event-log"></div>
      </div>

      <div class="panel">
        <h2>Tile Bellman Breakdown <span id="inspTitle" style="color:var(--cobalt-flow)"></span></h2>
        <div id="inspector">Click any tile to inspect its Q(s, a) values and transition odds.</div>
      </div>

      <div class="panel">
        <h2>Contraction Curve (log10 &Delta;)</h2>
        <svg id="chart" class="chart" viewBox="0 0 400 150"></svg>
      </div>
    </div>
  </div>
</div>

<script>
let state = null;
let selectedState = 0;
let viewMode = "q";
let playTimer = null;
let visitedTrail = new Set([0]);

async function api(path, body = null) {
  const res = await fetch(path, body ? {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  } : {});
  return res.json();
}

function setViewMode(mode) {
  viewMode = mode;
  document.getElementById("btnQMode").className = mode === "q" ? "active-mode" : "secondary";
  document.getElementById("btnVMode").className = mode === "v" ? "active-mode" : "secondary";
  render();
}

function qFill(val, minQ, maxQ) {
  const span = Math.max(1e-9, maxQ - minQ);
  const t = Math.max(0, Math.min(1, (val - minQ) / span));
  if (val < -1e-9) {
    const rAlpha = 0.16 + 0.55 * Math.min(1, Math.abs(val) / Math.max(1e-9, Math.abs(minQ)));
    return `rgba(220, 38, 38, ${rAlpha.toFixed(2)})`;
  }
  const bAlpha = 0.08 + 0.62 * t;
  return `rgba(0, 102, 204, ${bAlpha.toFixed(2)})`;
}

function actionIndexByDir(names) {
  const map = {left: -1, down: -1, right: -1, up: -1};
  names.forEach((n, i) => {
    const low = n.toLowerCase();
    if (low.includes("left")) map.left = i;
    if (low.includes("down")) map.down = i;
    if (low.includes("right")) map.right = i;
    if (low.includes("up")) map.up = i;
  });
  return map;
}

function tileSvg(s, qRow, minQ, maxQ, bestAct, cellType, isTerm, dirMap) {
  if (isTerm) {
    if (cellType === "H") {
      return `<svg class="q-svg" viewBox="0 0 100 100">
        <rect width="100" height="100" fill="#091e2c"/>
        <path d="M18,22 L42,46 L35,62 M78,18 L56,44 L68,72 M25,80 L48,55" stroke="#3b6e8c" stroke-width="2.5" fill="none" stroke-linecap="round"/>
      </svg>`;
    }
    if (cellType === "G") {
      return `<svg class="q-svg" viewBox="0 0 100 100">
        <rect width="100" height="100" fill="#dcfce7"/>
        <circle cx="50" cy="50" r="28" fill="#86efac" opacity="0.55"/>
      </svg>`;
    }
  }
  if (viewMode === "v" || dirMap.left < 0) {
    const v = state.V[s];
    return `<svg class="q-svg" viewBox="0 0 100 100">
      <rect width="100" height="100" fill="${qFill(v, minQ, maxQ)}"/>
    </svg>`;
  }
  const tris = [
    {dir: "up", idx: dirMap.up, pts: "0,0 100,0 50,50", tx: 50, ty: 17},
    {dir: "right", idx: dirMap.right, pts: "100,0 100,100 50,50", tx: 81, ty: 53},
    {dir: "down", idx: dirMap.down, pts: "0,100 100,100 50,50", tx: 50, ty: 88},
    {dir: "left", idx: dirMap.left, pts: "0,0 0,100 50,50", tx: 19, ty: 53},
  ];
  const smallGrid = state.cols > 6;
  const parts = tris.map(t => {
    const q = qRow[t.idx] ?? 0;
    const isBest = bestAct === t.idx && maxQ > minQ + 1e-9;
    const stroke = isBest ? "#004c99" : "rgba(13,37,56,0.16)";
    const sw = isBest ? "2.2" : "1";
    const label = smallGrid ? "" : `<text x="${t.tx}" y="${t.ty}" text-anchor="middle" font-size="10.5" font-weight="${isBest ? '700' : '600'}" fill="#0d2538">${q.toFixed(2)}</text>`;
    return `<polygon points="${t.pts}" fill="${qFill(q, minQ, maxQ)}" stroke="${stroke}" stroke-width="${sw}"/>${label}`;
  }).join("");
  return `<svg class="q-svg" viewBox="0 0 100 100">${parts}</svg>`;
}

function render() {
  if (!state) return;
  const envSelect = document.getElementById("envSelect");
  if (envSelect.options.length === 0) {
    for (const e of state.envs) {
      const opt = document.createElement("option");
      opt.value = e.id; opt.textContent = e.label;
      envSelect.appendChild(opt);
    }
  }
  envSelect.value = state.env_name;

  document.getElementById("sweepNum").textContent = `${state.sweep} / ${state.max_sweep}`;
  const lastD = state.sweep > 0 ? state.deltas[state.sweep - 1] : null;
  document.getElementById("lastDelta").textContent = lastD === null ? "-" : lastD.toExponential(2);
  document.getElementById("convStatus").textContent = state.converged ? "yes" : "no";

  const slider = document.getElementById("sweepSlider");
  slider.max = state.max_sweep;
  slider.value = state.sweep;

  const grid = document.getElementById("grid");
  grid.style.gridTemplateColumns = `repeat(${state.cols}, minmax(0, 1fr))`;
  grid.innerHTML = "";

  const allQ = state.Q.flat();
  const minQ = allQ.length ? Math.min(...allQ) : 0;
  const maxQ = allQ.length ? Math.max(...allQ) : 1;
  const dirMap = actionIndexByDir(state.action_names);

  const nCells = Math.min(state.rows * state.cols, state.n_states);
  for (let s = 0; s < nCells; s++) {
    const cellType = state.cells[s] || "F";
    const isTerm = state.terminal[s];
    const qRow = state.Q[s] || [];
    const bestAct = state.greedy_actions ? state.greedy_actions[s] : qRow.indexOf(Math.max(...qRow));
    const div = document.createElement("div");
    div.className = "tile"
      + (cellType === "H" ? " hole" : "")
      + (cellType === "G" ? " goal" : "")
      + (s === selectedState ? " selected" : "")
      + (visitedTrail.has(s) ? " visited" : "")
      + (s === state.agent.state ? " agent-here" : "");
    div.onclick = () => inspectState(s);

    const tagText = cellType === "F" ? `s${s}` : `${cellType}·${s}`;
    const centerText = cellType === "H" ? "Hole" : (cellType === "G" ? "Goal" : state.V[s].toFixed(2));
    div.innerHTML = `
      ${tileSvg(s, qRow, minQ, maxQ, bestAct, cellType, isTerm, dirMap)}
      <span class="tile-tag tag-${cellType}">${tagText}</span>
      <span class="tile-center">${centerText}</span>
      ${s === state.agent.state ? '<div class="agent-puck" title="Agent"></div>' : ""}
    `;
    grid.appendChild(div);
  }

  const notice = document.getElementById("policyNotice");
  if (!state.policy_available && state.sweep === state.max_sweep) {
    notice.style.display = "block";
    notice.textContent = "Note: greedy_policy() in bellman/exact.py is still a stub, so 'Step Greedy Policy' waits on that. Manual arrow controls and Q-triangles already work!";
  } else {
    notice.style.display = "none";
  }

  document.getElementById("agentState").textContent = state.agent.state;
  document.getElementById("agentSteps").textContent = state.agent.steps;
  document.getElementById("agentReturn").textContent = state.agent.return.toFixed(3);
  document.getElementById("lastEvent").textContent = state.agent.last_event;

  renderDpad(dirMap);
  renderChart();
}

function renderDpad(dirMap) {
  const dpad = document.getElementById("dpad");
  if (dirMap.up < 0) {
    dpad.innerHTML = "";
    state.action_names.forEach((name, idx) => {
      const b = document.createElement("button");
      b.className = "secondary";
      b.textContent = name;
      b.onclick = () => stepEnv(idx);
      dpad.appendChild(b);
    });
    return;
  }
  dpad.innerHTML = `
    <div></div><button class="secondary" onclick="stepEnv(${dirMap.up})">↑ Up</button><div></div>
    <button class="secondary" onclick="stepEnv(${dirMap.left})">← Left</button>
    <button class="secondary" onclick="stepEnv(${dirMap.down})">↓ Down</button>
    <button class="secondary" onclick="stepEnv(${dirMap.right})">→ Right</button>
  `;
}

function renderChart() {
  const svg = document.getElementById("chart");
  const deltas = state.deltas.slice(0, state.sweep);
  if (deltas.length === 0) {
    svg.innerHTML = '<text x="200" y="80" fill="#476278" font-size="12" text-anchor="middle">Step or play sweeps to plot contraction</text>';
    return;
  }
  const logs = deltas.map(d => Math.log10(Math.max(d, 1e-16)));
  const minY = Math.min(...logs, -10);
  const maxY = Math.max(...logs, 0);
  const w = 376, h = 115, ox = 12, oy = 20;
  const pts = logs.map((ly, i) => {
    const x = ox + (deltas.length === 1 ? w / 2 : (i / (deltas.length - 1)) * w);
    const y = oy + (1 - (ly - minY) / Math.max(1e-9, maxY - minY)) * h;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  svg.innerHTML = `
    <polyline fill="none" stroke="#0066cc" stroke-width="2.5" stroke-linejoin="round" points="${pts}" />
    <text x="12" y="14" fill="#476278" font-size="10.5">max log10(&Delta;)=${maxY.toFixed(1)} · latest=${logs[logs.length - 1].toFixed(2)}</text>
  `;
}

async function loadEnv() {
  stopPlay();
  state = await api("/api/load", {
    env: document.getElementById("envSelect").value,
    gamma: parseFloat(document.getElementById("gammaInput").value),
    tol: parseFloat(document.getElementById("tolInput").value),
  });
  selectedState = 0;
  visitedTrail = new Set([state.agent.state]);
  render();
  inspectState(0);
}

async function stepSweep(n) {
  state = await api("/api/sweep", {count: n});
  render();
  inspectState(selectedState);
}

async function runAll() {
  stopPlay();
  state = await api("/api/converge", {});
  render();
  inspectState(selectedState);
}

async function previewSweep(idx) {
  stopPlay();
  state = await api(`/api/state?sweep=${idx}`);
  render();
  inspectState(selectedState);
}

async function stepEnv(action) {
  state = await api("/api/env/step", {action});
  if (state.agent.steps === 0) visitedTrail = new Set([state.agent.state]);
  else visitedTrail.add(state.agent.state);
  render();
  inspectState(state.agent.state);
}

async function resetEnv() {
  state = await api("/api/env/reset", {});
  visitedTrail = new Set([state.agent.state]);
  render();
  inspectState(state.agent.state);
}

async function inspectState(s) {
  selectedState = s;
  const sweepParam = state ? `&sweep=${state.sweep}` : "";
  const info = await api(`/api/inspect?s=${s}${sweepParam}`);
  document.getElementById("inspTitle").textContent = `s=${info.state} · V=${info.V.toFixed(4)}${info.terminal ? " (terminal)" : ""}`;
  const html = info.actions.map(a => {
    const trans = a.transitions.map(t => `s'=${t.next_state} (${(t.prob * 100).toFixed(0)}%)`).join(", ");
    return `<div class="bellman-row${a.is_best ? ' best' : ''}">
      <strong>${a.name}</strong>: Q = <strong>${a.q_value.toFixed(4)}</strong>${a.is_best ? ' ★' : ''}<br/>
      <span style="color:var(--slate-ink)">E[r]=${a.expected_reward.toFixed(3)} · ${trans}</span>
    </div>`;
  }).join("");
  document.getElementById("inspector").innerHTML = html;
}

function stopPlay() {
  if (playTimer) { clearInterval(playTimer); playTimer = null; }
  document.getElementById("playBtn").textContent = "Play Sweeps";
}

function togglePlay() {
  if (playTimer) { stopPlay(); return; }
  document.getElementById("playBtn").textContent = "Pause";
  playTimer = setInterval(async () => {
    if (!state || state.converged) { stopPlay(); return; }
    await stepSweep(1);
  }, 250);
}

window.addEventListener("keydown", (e) => {
  if (!state || ["INPUT", "SELECT"].includes(document.activeElement.tagName)) return;
  const dirMap = actionIndexByDir(state.action_names);
  const keyMap = {ArrowLeft: dirMap.left, ArrowDown: dirMap.down, ArrowRight: dirMap.right, ArrowUp: dirMap.up};
  if (e.key in keyMap && keyMap[e.key] >= 0) {
    e.preventDefault();
    stepEnv(keyMap[e.key]);
  }
});

api("/api/state").then(s => { state = s; visitedTrail = new Set([s.agent.state]); render(); inspectState(0); });
</script>
</body>
</html>
"""


def make_handler(session: SessionState):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", 0))
            return json.loads(self.rfile.read(length)) if length else {}

        def log_message(self, format, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            qs = parse_qs(parsed.query)
            with session.lock:
                if parsed.path == "/api/state":
                    sweep = int(qs["sweep"][0]) if "sweep" in qs else None
                    self._send_json(session.snapshot(sweep))
                elif parsed.path == "/api/inspect":
                    s = int(qs.get("s", [0])[0])
                    sweep = int(qs["sweep"][0]) if "sweep" in qs else None
                    self._send_json(session.state_details(s, sweep))
                else:
                    self._send_json({"error": "not found"}, status=404)

        def do_POST(self):
            body = self._read_json()
            with session.lock:
                if self.path == "/api/load":
                    self._send_json(session.load(
                        body.get("env", session.env_name),
                        body.get("gamma", session.gamma),
                        body.get("tol", session.tol),
                    ))
                elif self.path == "/api/sweep":
                    self._send_json(session.step_sweep(int(body.get("count", 1))))
                elif self.path == "/api/converge":
                    self._send_json(session.run_to_convergence())
                elif self.path == "/api/env/step":
                    self._send_json(session.step_env(body.get("action")))
                elif self.path == "/api/env/reset":
                    self._send_json(session.reset_episode())
                else:
                    self._send_json({"error": "not found"}, status=404)

    return Handler


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="frozen_lake")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    session = SessionState(env_name=args.env, gamma=args.gamma, tol=args.tol)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(session))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Value Iteration UI running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()


if __name__ == "__main__":
    main()
