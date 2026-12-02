"""Interactive browser UI for Policy Iteration (Evaluate -> Improve -> Rollout Snake).

    .venv/bin/python scripts/visualize_pi.py
    .venv/bin/python scripts/visualize_pi.py --env frozen_lake_det --gamma 0.99 --port 8766
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np

from rl_playground.algorithms.planning.policy_iteration import PolicyIteration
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
    ("frozen_lake_det", "Frozen Lake 4x4 (deterministic)"),
    ("frozen_lake", "Frozen Lake 4x4 (slippery)"),
    ("gridworld", "GridWorld 4x4 (step -0.04)"),
    ("frozen_lake_8x8", "Frozen Lake 8x8 (slippery)"),
    ("cliff_walking", "Cliff Walking 4x12"),
    ("cliff_walking_slippery", "Cliff Walking 4x12 (slippery)"),
]


def _grid_metadata(env, env_name: str, n_states: int):
    if isinstance(env, FrozenLake):
        rows, cols = env.n_rows, env.n_cols
        cells = [cell for row in env.desc for cell in row]
        return rows, cols, cells, int(env.start)
    if env_name in ("cliff_walking", "cliff_walking_slippery"):
        rows, cols = 4, 12
        cells = ["F"] * (rows * cols)
        cells[3 * cols + 0] = "S"
        for c in range(1, cols - 1):
            cells[3 * cols + c] = "H"
        cells[3 * cols + (cols - 1)] = "G"
        return rows, cols, cells, 3 * cols
    side = int(np.ceil(np.sqrt(n_states)))
    return side, side, ["F"] * n_states, 0


def _move_on_grid(s: int, action_name: str, rows: int, cols: int) -> int:
    r, c = divmod(s, cols)
    low = action_name.lower()
    if "left" in low:
        c = max(0, c - 1)
    elif "right" in low:
        c = min(cols - 1, c + 1)
    elif "up" in low:
        r = max(0, r - 1)
    elif "down" in low:
        r = min(rows - 1, r + 1)
    return r * cols + c


def _is_uniform(pi_row: np.ndarray) -> bool:
    return bool(np.allclose(pi_row, pi_row[0]))


class PolicyIterationSession:
    def __init__(self, env_name: str = "frozen_lake_det", gamma: float = 0.99, eval_tol: float = 1e-10):
        self.lock = threading.Lock()
        self.load(env_name, gamma, eval_tol)

    def load(self, env_name: str, gamma: float, eval_tol: float) -> dict:
        self.env_name = env_name
        self.gamma = float(gamma)
        self.eval_tol = float(eval_tol)
        self.env = make_env(env_name)
        self.mdp = from_env(self.env, self.gamma)
        self.cfg = PlanningConfig(gamma=self.gamma, tol=1e-8, eval_tol=self.eval_tol)
        self.planner = PolicyIteration(self.mdp, self.cfg)
        self.rows, self.cols, self.cells, self.start_state = _grid_metadata(
            self.env, env_name, self.mdp.n_states
        )
        self.action_names = ACTION_NAMES.get(env_name, [str(i) for i in range(self.mdp.n_actions)])
        self.next_phase = "evaluate"  # alternates: "evaluate" -> "improve"
        self.round_num = 0
        self.eval_sweep_count = 0
        self.eval_last_delta = None
        self.eval_deltas = []
        self._evaluator = None
        self.history = [self._record("init", 0.0, [], eval_sweeps=0, eval_delta=None)]
        self.rollout_trace = None
        return self.snapshot()

    def _record(
        self,
        phase: str,
        v_diff: float,
        flipped_states: list[int],
        eval_sweeps: int = 0,
        eval_delta: float | None = None,
    ) -> dict:
        return {
            "round": self.round_num,
            "phase": phase,  # "init" | "evaluating" | "evaluate" | "improve"
            "v_diff": float(v_diff),
            "eval_sweeps": int(eval_sweeps),
            "eval_delta": None if eval_delta is None else float(eval_delta),
            "V": self.planner.V.copy(),
            "pi": self.planner.pi.copy(),
            "flipped": list(flipped_states),
            "improvements": int(self.planner.improvements),
            "stable": bool(self.planner.stable),
        }

    def _ensure_evaluator(self) -> None:
        if self._evaluator is None:
            from rl_playground.algorithms.planning.policy_evaluation import PolicyEvaluation

            self.round_num += 1
            self.eval_sweep_count = 0
            self.eval_last_delta = None
            self.eval_deltas = []
            self._v_before_eval = self.planner.V.copy()
            self._evaluator = PolicyEvaluation(self.mdp, self.cfg, pi=self.planner.pi)
            self._evaluator.V = self.planner.V.copy()

    def step_eval_sweep(self, count: int = 1) -> dict:
        if self.planner.stable or self.next_phase != "evaluate":
            return self.snapshot()
        self._ensure_evaluator()
        converged_eval = False
        for _ in range(count):
            delta = float(self._evaluator.sweep())
            self.eval_sweep_count += 1
            self.eval_last_delta = delta
            self.eval_deltas.append(delta)
            self.planner.V = self._evaluator.V.copy()
            if delta < self.eval_tol:
                converged_eval = True
                break
        v_diff = float(np.max(np.abs(self.planner.V - self._v_before_eval)))
        if converged_eval:
            self.history.append(
                self._record("evaluate", v_diff, [], eval_sweeps=self.eval_sweep_count, eval_delta=self.eval_last_delta)
            )
            self._evaluator = None
            self.next_phase = "improve"
        else:
            self.history.append(
                self._record("evaluating", v_diff, [], eval_sweeps=self.eval_sweep_count, eval_delta=self.eval_last_delta)
            )
        return self.snapshot()

    def step_phase(self) -> dict:
        if self.planner.stable:
            return self.snapshot()
        if self.next_phase == "evaluate":
            self._ensure_evaluator()
            while True:
                delta = float(self._evaluator.sweep())
                self.eval_sweep_count += 1
                self.eval_last_delta = delta
                self.eval_deltas.append(delta)
                self.planner.V = self._evaluator.V.copy()
                if delta < self.eval_tol or self.eval_sweep_count >= 10_000:
                    break
            v_diff = float(np.max(np.abs(self.planner.V - self._v_before_eval)))
            self.history.append(
                self._record("evaluate", v_diff, [], eval_sweeps=self.eval_sweep_count, eval_delta=self.eval_last_delta)
            )
            self._evaluator = None
            self.next_phase = "improve"
        else:
            pi_before = self.planner.pi.copy()
            changed = bool(self.planner._improve())
            flipped = [
                s
                for s in range(self.mdp.n_states)
                if not self.mdp.terminal[s] and not np.allclose(pi_before[s], self.planner.pi[s])
            ]
            if not changed:
                self.planner.stable = True
            self.history.append(self._record("improve", 0.0, flipped))
            self.next_phase = "evaluate"
            self.rollout_trace = self._simulate_rollout()
        return self.snapshot()

    def step_round(self) -> dict:
        if self.planner.stable:
            return self.snapshot()
        if self.next_phase == "evaluate":
            self.step_phase()
        if not self.planner.stable and self.next_phase == "improve":
            self.step_phase()
        return self.snapshot()

    def converge(self, max_rounds: int = 50) -> dict:
        for _ in range(max_rounds):
            if self.planner.stable:
                break
            self.step_round()
        return self.snapshot()

    def _intended_snake(self, pi: np.ndarray) -> dict:
        """Follow the greedy policy arrows deterministically from Start."""
        path = [self.start_state]
        actions = []
        seen = {self.start_state}
        cur = self.start_state
        status = "running"
        for _ in range(self.rows * self.cols + 2):
            if self.mdp.terminal[cur]:
                cell = self.cells[cur] if cur < len(self.cells) else "F"
                status = "goal" if cell == "G" else "hole"
                break
            if _is_uniform(pi[cur]):
                status = "uniform"
                break
            a = int(np.argmax(pi[cur]))
            nxt = _move_on_grid(cur, self.action_names[a], self.rows, self.cols)
            actions.append(self.action_names[a])
            path.append(nxt)
            if nxt in seen:
                status = "loop"
                break
            seen.add(nxt)
            cur = nxt
        return {"states": path, "actions": actions, "status": status}

    def _simulate_rollout(self, seed: int | None = None, max_steps: int = 100) -> dict:
        """Run one real episode in self.env following self.planner.pi."""
        obs, _ = self.env.reset(seed=seed)
        cur = int(obs)
        states = [cur]
        steps_log = []
        total_reward = 0.0
        outcome = "timeout"
        rng = np.random.default_rng(seed)
        for _ in range(max_steps):
            probs = self.planner.pi[cur]
            if _is_uniform(probs):
                action = int(rng.integers(0, self.mdp.n_actions))
            else:
                action = int(np.argmax(probs))
            res = self.env.step(action)
            nxt = int(res.obs)
            total_reward += float(res.reward)
            intended_nxt = _move_on_grid(cur, self.action_names[action], self.rows, self.cols)
            slipped = nxt != intended_nxt
            steps_log.append({
                "s": cur,
                "action": self.action_names[action],
                "s_next": nxt,
                "reward": float(res.reward),
                "slipped": slipped,
            })
            states.append(nxt)
            cur = nxt
            if res.done:
                cell = self.cells[cur] if cur < len(self.cells) else "F"
                if cell == "G" or total_reward > 0:
                    outcome = "goal"
                elif cell == "H":
                    outcome = "hole"
                else:
                    outcome = "done"
                break
        return {
            "states": states,
            "steps": steps_log,
            "n_steps": len(steps_log),
            "total_reward": float(total_reward),
            "outcome": outcome,
        }

    def run_rollout(self, episodes: int = 100) -> dict:
        self.rollout_trace = self._simulate_rollout()
        wins = 0
        holes = 0
        total_ret = 0.0
        for ep in range(episodes):
            tr = self._simulate_rollout(seed=1000 + ep)
            total_ret += tr["total_reward"]
            if tr["outcome"] == "goal":
                wins += 1
            elif tr["outcome"] == "hole":
                holes += 1
        self.rollout_trace["eval_summary"] = {
            "episodes": episodes,
            "win_rate": wins / episodes,
            "hole_rate": holes / episodes,
            "mean_return": total_ret / episodes,
        }
        return self.snapshot()

    def snapshot(self, step_idx: int | None = None) -> dict:
        idx = len(self.history) - 1 if step_idx is None else max(0, min(step_idx, len(self.history) - 1))
        rec = self.history[idx]
        V = rec["V"]
        pi = rec["pi"]
        Q = np.zeros((self.mdp.n_states, self.mdp.n_actions), dtype=float)
        for s in range(self.mdp.n_states):
            if not self.mdp.terminal[s]:
                Q[s] = self.mdp.R[s] + self.mdp.gamma * (self.mdp.P[s] @ V)
        chosen_actions = [
            -1 if (self.mdp.terminal[s] or _is_uniform(pi[s])) else int(np.argmax(pi[s]))
            for s in range(self.mdp.n_states)
        ]
        return {
            "env_name": self.env_name,
            "envs": [{"id": eid, "label": label} for eid, label in SUPPORTED_ENVS],
            "gamma": self.gamma,
            "eval_tol": self.eval_tol,
            "rows": self.rows,
            "cols": self.cols,
            "cells": self.cells,
            "n_states": self.mdp.n_states,
            "n_actions": self.mdp.n_actions,
            "action_names": self.action_names,
            "terminal": self.mdp.terminal.tolist(),
            "step_idx": idx,
            "max_step": len(self.history) - 1,
            "round": rec["round"],
            "phase": rec["phase"],
            "next_phase": "done" if self.planner.stable else self.next_phase,
            "v_diff": rec["v_diff"],
            "eval_sweeps": rec["eval_sweeps"],
            "eval_delta": rec["eval_delta"],
            "flipped": rec["flipped"],
            "improvements": rec["improvements"],
            "stable": rec["stable"],
            "V": V.tolist(),
            "Q": Q.tolist(),
            "chosen_actions": chosen_actions,
            "intended_snake": self._intended_snake(pi),
            "rollout": self.rollout_trace if idx == len(self.history) - 1 else None,
            "timeline": [
                {
                    "idx": i,
                    "round": h["round"],
                    "phase": h["phase"],
                    "v_diff": h["v_diff"],
                    "eval_sweeps": h["eval_sweeps"],
                    "eval_delta": h["eval_delta"],
                    "n_flipped": len(h["flipped"]),
                    "stable": h["stable"],
                }
                for i, h in enumerate(self.history)
            ],
        }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Policy Iteration Studio · Evaluate, Improve &amp; Snake</title>
<style>
  :root {
    --bg: #f4f7f6;
    --surface: #ffffff;
    --ink: #10242b;
    --muted: #526970;
    --border: #cfdcd9;
    --eval-color: #1d4ed8;
    --eval-soft: #eff6ff;
    --imp-color: #059669;
    --imp-soft: #ecfdf5;
    --snake-intended: #10b981;
    --snake-real: #f59e0b;
    --hole-bg: #13222b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Avenir Next", "Plus Jakarta Sans", -apple-system, sans-serif;
    background: linear-gradient(160deg, #f8fbfa 0%, var(--bg) 60%, #e7f0ee 100%);
    color: var(--ink);
    min-height: 100vh;
    padding: 22px;
  }
  .shell { max-width: 1280px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 12px; padding-bottom: 14px; margin-bottom: 16px; border-bottom: 1px solid var(--border);
  }
  h1 { margin: 0; font-size: 25px; letter-spacing: -0.02em; }
  .sub { margin: 4px 0 0; font-size: 13.5px; color: var(--muted); }
  .phase-pills { display: flex; gap: 8px; align-items: center; }
  .pill {
    padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 700;
    border: 1.5px solid var(--border); color: var(--muted); background: var(--surface);
    transition: all 0.2s ease;
  }
  .pill.active-eval { border-color: var(--eval-color); background: var(--eval-soft); color: var(--eval-color); }
  .pill.active-imp { border-color: var(--imp-color); background: var(--imp-soft); color: var(--imp-color); }
  .pill.active-done { border-color: #047857; background: #047857; color: #fff; }
  .toolbar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 12px 14px; margin-bottom: 16px;
  }
  label { font-size: 11.5px; font-weight: 700; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }
  select, input[type=number] {
    background: var(--bg); color: var(--ink); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 10px; font-size: 13px;
  }
  button {
    border: 1px solid transparent; border-radius: 8px; padding: 8px 13px;
    font-size: 13px; font-weight: 600; cursor: pointer; color: #fff;
    background: var(--ink); transition: transform 0.08s ease, filter 0.15s ease;
  }
  button:hover { filter: brightness(1.08); }
  button:active { transform: translateY(1px); }
  button.eval-btn { background: var(--eval-color); }
  button.imp-btn { background: var(--imp-color); }
  button.snake-btn { background: #d97706; }
  button.secondary { background: var(--bg); color: var(--ink); border-color: var(--border); }
  .workspace {
    display: grid; grid-template-columns: minmax(440px, 1.45fr) minmax(330px, 1fr);
    gap: 18px; align-items: start;
  }
  @media (max-width: 980px) { .workspace { grid-template-columns: 1fr; } }
  .stage, .panel {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 15px 16px;
  }
  .stage-header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; margin-bottom: 12px;
  }
  .metrics { display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; color: var(--muted); }
  .metrics strong { color: var(--ink); font-variant-numeric: tabular-nums; }
  .board-wrap {
    position: relative;
    background: #e5efec; border: 1px solid var(--border);
    border-radius: 14px; padding: 10px;
  }
  .grid { display: grid; gap: 8px; position: relative; z-index: 1; }
  .tile {
    position: relative; aspect-ratio: 1 / 1; min-height: 76px;
    border-radius: 10px; padding: 6px;
    border: 1.5px solid rgba(16, 36, 43, 0.14);
    background: #fff; cursor: pointer;
    display: flex; flex-direction: column; justify-content: space-between;
    transition: transform 0.12s ease, border-color 0.2s ease, box-shadow 0.2s ease;
  }
  .tile:hover { transform: scale(1.02); border-color: var(--eval-color); z-index: 4; }
  .tile.flipped {
    border: 2.5px solid var(--imp-color);
    box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.2);
  }
  .tile.hole { background: var(--hole-bg) !important; color: #cbd5e1; border-color: #29414f; }
  .tile.goal { background: #dcfce7 !important; color: #14532d; border-color: #4ade80; }
  .tile-top { display: flex; justify-content: space-between; align-items: center; font-size: 10.5px; }
  .badge { font-weight: 700; padding: 1px 5px; border-radius: 4px; font-size: 10px; }
  .b-S { background: #dbeafe; color: #1e40af; }
  .b-G { background: #15803d; color: #fff; }
  .b-H { background: #334155; color: #e2e8f0; }
  .b-F { background: rgba(255,255,255,0.7); color: var(--muted); }
  .tile-arrow {
    text-align: center; font-size: 24px; line-height: 1; font-weight: 800;
    color: var(--ink);
  }
  .tile.flipped .tile-arrow { color: var(--imp-color); }
  .tile-val {
    text-align: center; font-size: 12px; font-weight: 700;
    font-variant-numeric: tabular-nums;
  }
  .snake-overlay {
    position: absolute; inset: 10px; width: calc(100% - 20px); height: calc(100% - 20px);
    pointer-events: none; z-index: 3; overflow: visible;
  }
  .snake-path {
    fill: none; stroke-linecap: round; stroke-linejoin: round;
    transition: stroke-dashoffset 0.15s linear;
  }
  .snake-legend {
    display: flex; flex-wrap: wrap; gap: 14px; align-items: center;
    margin-top: 10px; font-size: 12.5px; color: var(--muted);
  }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; }
  .slider-row {
    display: flex; align-items: center; gap: 10px; margin-top: 12px;
    font-size: 12.5px; font-weight: 600; color: var(--muted);
  }
  input[type=range] { flex: 1; accent-color: var(--imp-color); }
  .sidebar { display: flex; flex-direction: column; gap: 14px; }
  .panel h2 { margin: 0 0 8px; font-size: 15px; }
  .timeline { display: flex; flex-direction: column; gap: 6px; max-height: 205px; overflow-y: auto; }
  .t-item {
    display: flex; justify-content: space-between; align-items: center;
    padding: 7px 10px; border-radius: 8px; font-size: 12.5px; cursor: pointer;
    border: 1px solid var(--border); background: var(--bg);
  }
  .t-item.active { border-color: var(--ink); background: #fff; font-weight: 700; }
  .tag { padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .tag-eval { background: var(--eval-soft); color: var(--eval-color); }
  .tag-imp { background: var(--imp-soft); color: var(--imp-color); }
  .tag-init { background: #e2e8f0; color: #334155; }
  .outcome-box {
    margin-top: 10px; padding: 10px 12px; border-radius: 10px;
    background: var(--bg); border: 1px solid var(--border); font-size: 13px; line-height: 1.5;
  }
  .outcome-goal { background: #ecfdf5; border-color: #6ee7b7; color: #065f46; }
  .outcome-hole { background: #fef2f2; border-color: #fca5a5; color: #991b1b; }
  .step-chips {
    display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; max-height: 110px; overflow-y: auto;
  }
  .chip {
    font-size: 11px; padding: 2px 7px; border-radius: 6px;
    background: #fff; border: 1px solid var(--border); font-variant-numeric: tabular-nums;
  }
  .chip.slip { border-color: #f59e0b; background: #fffbeb; color: #92400e; }
</style>
</head>
<body>
<div class="shell">
  <header>
    <div>
      <h1>Policy Iteration Studio</h1>
      <p class="sub">Step through <strong>1. Policy Evaluation</strong> (blue) and <strong>2. Policy Improvement</strong> (emerald), then watch the policy snake slither across the actual environment.</p>
    </div>
    <div class="phase-pills">
      <span id="pillEval" class="pill">1. Evaluate V<sup>&pi;</sup></span>
      <span id="pillImp" class="pill">2. Improve &pi;</span>
      <span id="pillDone" class="pill">Optimal &pi;*</span>
    </div>
  </header>

  <div class="toolbar">
    <label>Environment
      <select id="envSelect"></select>
    </label>
    <label>Discount (&gamma;)
      <input id="gammaInput" type="number" step="0.01" min="0" max="1" value="0.99" style="width:80px" />
    </label>
    <label>Eval Tolerance
      <input id="tolInput" type="number" step="1e-10" min="0" value="1e-10" style="width:98px" />
    </label>
    <button class="secondary" onclick="loadEnv()">Load / Reset</button>
    <button id="evalSweepBtn" class="eval-btn" onclick="stepEvalSweep(1)">+1 Eval Sweep</button>
    <button id="playEvalBtn" class="secondary" onclick="togglePlayEval()">Play Eval</button>
    <button id="stepPhaseBtn" class="eval-btn" onclick="stepPhase()">Finish Eval</button>
    <button class="secondary" onclick="stepRound()">Full Round</button>
    <button class="imp-btn" onclick="convergeAll()">Converge to &pi;*</button>
    <button class="snake-btn" onclick="runRollout()">Slither Live Rollout</button>
  </div>

  <div class="workspace">
    <div class="stage">
      <div class="stage-header">
        <div class="metrics">
          <span>Round: <strong id="roundNum">0</strong></span>
          <span>Eval Sweep: <strong id="evalSweepNum">0</strong></span>
          <span>Eval &Delta;: <strong id="evalDeltaVal">-</strong></span>
          <span>Improvements: <strong id="impCount">0</strong></span>
          <span>Stable: <strong id="stableFlag">no</strong></span>
        </div>
        <div style="display:flex; gap:6px;">
          <button id="toggleIntended" class="secondary" onclick="toggleSnake('intended')">Intended Snake: ON</button>
          <button id="toggleReal" class="secondary" onclick="toggleSnake('real')">Actual Rollout: ON</button>
        </div>
      </div>

      <div class="board-wrap">
        <div id="grid" class="grid"></div>
        <svg id="snakeSvg" class="snake-overlay"></svg>
      </div>

      <div class="snake-legend">
        <span><span class="dot" style="background:var(--snake-intended)"></span>Intended policy snake (following arrows from Start)</span>
        <span><span class="dot" style="background:var(--snake-real)"></span>Actual env rollout snake (with real slips &amp; outcome)</span>
      </div>

      <div class="slider-row">
        <span>History</span>
        <input id="histSlider" type="range" min="0" max="0" value="0" oninput="previewStep(this.value)" />
      </div>
    </div>

    <div class="sidebar">
      <div class="panel">
        <h2>End-of-Day Policy &amp; Actual Outcome</h2>
        <div id="outcomeBox" class="outcome-box">
          Run Policy Evaluation &rarr; Policy Improvement to see what path the policy picks and how it finishes in the live environment.
        </div>
        <div id="stepChips" class="step-chips"></div>
      </div>

      <div class="panel">
        <h2>Evaluate / Improve Timeline</h2>
        <div id="timeline" class="timeline"></div>
      </div>
    </div>
  </div>
</div>

<script>
let state = null;
let showIntended = true;
let showReal = true;
let snakeAnimId = null;
let evalPlayTimer = null;

async function api(path, body = null) {
  const res = await fetch(path, body ? {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  } : {});
  return res.json();
}

function arrowFor(name) {
  const n = (name || "").toLowerCase();
  if (n.includes("left")) return "←";
  if (n.includes("right")) return "→";
  if (n.includes("up")) return "↑";
  if (n.includes("down")) return "↓";
  return name;
}

function toggleSnake(which) {
  if (which === "intended") {
    showIntended = !showIntended;
    document.getElementById("toggleIntended").textContent = `Intended Snake: ${showIntended ? "ON" : "OFF"}`;
  } else {
    showReal = !showReal;
    document.getElementById("toggleReal").textContent = `Actual Rollout: ${showReal ? "ON" : "OFF"}`;
  }
  drawSnakes(false);
}

function valueBg(v, minV, maxV) {
  const span = Math.max(1e-9, maxV - minV);
  const t = Math.max(0, Math.min(1, (v - minV) / span));
  if (v < -1e-9) {
    const a = 0.1 + 0.35 * Math.min(1, Math.abs(v) / Math.max(1e-9, Math.abs(minV)));
    return `rgba(220, 38, 38, ${a.toFixed(2)})`;
  }
  return `rgba(29, 78, 216, ${(0.05 + 0.36 * t).toFixed(2)})`;
}

function render(animateSnake = true) {
  if (!state) return;
  const sel = document.getElementById("envSelect");
  if (sel.options.length === 0) {
    for (const e of state.envs) {
      const o = document.createElement("option");
      o.value = e.id; o.textContent = e.label;
      sel.appendChild(o);
    }
  }
  sel.value = state.env_name;

  // Phase pills & next button
  const pEval = document.getElementById("pillEval");
  const pImp = document.getElementById("pillImp");
  const pDone = document.getElementById("pillDone");
  pEval.className = "pill" + ((state.phase === "evaluate" || state.phase === "evaluating") ? " active-eval" : "");
  pImp.className = "pill" + (state.phase === "improve" && !state.stable ? " active-imp" : "");
  pDone.className = "pill" + (state.stable ? " active-done" : "");

  const btn = document.getElementById("stepPhaseBtn");
  const sweepBtn = document.getElementById("evalSweepBtn");
  const playBtn = document.getElementById("playEvalBtn");
  const inEval = state.next_phase === "evaluate";
  sweepBtn.disabled = !inEval;
  playBtn.disabled = !inEval;
  sweepBtn.style.opacity = inEval ? "1" : "0.45";
  playBtn.style.opacity = inEval ? "1" : "0.45";
  if (inEval) {
    btn.className = "eval-btn";
    btn.textContent = state.phase === "evaluating" ? "Finish Evaluation" : "1. Evaluate to Tol";
  } else if (state.next_phase === "improve") {
    btn.className = "imp-btn";
    btn.textContent = "2. Improve Policy";
  } else {
    btn.className = "secondary";
    btn.textContent = "Policy Converged (π*)";
  }

  document.getElementById("roundNum").textContent = state.round;
  document.getElementById("evalSweepNum").textContent = state.eval_sweeps || 0;
  document.getElementById("evalDeltaVal").textContent =
    state.eval_delta === null || state.eval_delta === undefined ? "-" : state.eval_delta.toExponential(2);
  document.getElementById("impCount").textContent = state.improvements;
  document.getElementById("stableFlag").textContent = state.stable ? "yes" : "no";

  const slider = document.getElementById("histSlider");
  slider.max = state.max_step;
  slider.value = state.step_idx;

  // Grid tiles
  const grid = document.getElementById("grid");
  grid.style.gridTemplateColumns = `repeat(${state.cols}, minmax(0, 1fr))`;
  grid.innerHTML = "";
  const flippedSet = new Set(state.flipped);
  const liveV = state.V.filter((_, i) => !state.terminal[i]);
  const minV = liveV.length ? Math.min(...liveV) : 0;
  const maxV = liveV.length ? Math.max(...liveV) : 1;

  const nCells = Math.min(state.rows * state.cols, state.n_states);
  for (let s = 0; s < nCells; s++) {
    const cellType = state.cells[s] || "F";
    const isTerm = state.terminal[s];
    const actIdx = state.chosen_actions[s];
    const arrow = isTerm ? (cellType === "G" ? "★" : "✕") : (actIdx < 0 ? "·" : arrowFor(state.action_names[actIdx]));
    const tile = document.createElement("div");
    tile.className = "tile"
      + (cellType === "H" ? " hole" : "")
      + (cellType === "G" ? " goal" : "")
      + (flippedSet.has(s) ? " flipped" : "");
    tile.dataset.state = s;
    if (!isTerm) tile.style.background = valueBg(state.V[s], minV, maxV);
    tile.innerHTML = `
      <div class="tile-top">
        <span>s${s}</span>
        <span class="badge b-${cellType}">${cellType}</span>
      </div>
      <div class="tile-arrow">${arrow}</div>
      <div class="tile-val">${isTerm ? (cellType === "G" ? "Goal" : "Hole") : state.V[s].toFixed(3)}</div>
    `;
    grid.appendChild(tile);
  }

  renderOutcome();
  renderTimeline();
  requestAnimationFrame(() => drawSnakes(animateSnake));
}

function tileCenter(s) {
  const grid = document.getElementById("grid");
  const tile = grid.querySelector(`.tile[data-state="${s}"]`);
  if (!tile) return null;
  const gr = grid.getBoundingClientRect();
  const tr = tile.getBoundingClientRect();
  return {
    x: tr.left - gr.left + tr.width / 2,
    y: tr.top - gr.top + tr.height / 2,
  };
}

function buildSmoothPath(points, jitter = 0) {
  if (points.length < 2) return "";
  const pts = points.map((p, i) => ({
    x: p.x + jitter * Math.sin(i * 1.4),
    y: p.y + jitter * Math.cos(i * 1.4),
  }));
  let d = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
  for (let i = 1; i < pts.length; i++) {
    const prev = pts[i - 1], cur = pts[i];
    const mx = (prev.x + cur.x) / 2;
    const my = (prev.y + cur.y) / 2;
    d += ` Q ${prev.x.toFixed(1)} ${prev.y.toFixed(1)} ${mx.toFixed(1)} ${my.toFixed(1)}`;
  }
  const last = pts[pts.length - 1];
  d += ` L ${last.x.toFixed(1)} ${last.y.toFixed(1)}`;
  return d;
}

function drawSnakes(animate = true) {
  const svg = document.getElementById("snakeSvg");
  const grid = document.getElementById("grid");
  const w = grid.clientWidth, h = grid.clientHeight;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.innerHTML = "";
  if (snakeAnimId) { cancelAnimationFrame(snakeAnimId); snakeAnimId = null; }

  const layers = [];
  if (showIntended && state.intended_snake && state.intended_snake.states.length > 1) {
    const pts = state.intended_snake.states.map(tileCenter).filter(Boolean);
    layers.push({pts, color: "#10b981", width: 8, opacity: 0.72, jitter: 0, dash: false});
  }
  if (showReal && state.rollout && state.rollout.states.length > 1) {
    const pts = state.rollout.states.map(tileCenter).filter(Boolean);
    layers.push({pts, color: "#f59e0b", width: 5, opacity: 0.92, jitter: 5, dash: true});
  }

  const animatedEls = [];
  for (const layer of layers) {
    const d = buildSmoothPath(layer.pts, layer.jitter);
    if (!d) continue;
    const ns = "http://www.w3.org/2000/svg";
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", d);
    path.setAttribute("class", "snake-path");
    path.setAttribute("stroke", layer.color);
    path.setAttribute("stroke-width", layer.width);
    path.setAttribute("stroke-opacity", layer.opacity);
    svg.appendChild(path);

    const len = path.getTotalLength();
    const head = document.createElementNS(ns, "circle");
    head.setAttribute("r", layer.width * 0.85);
    head.setAttribute("fill", layer.color);
    head.setAttribute("stroke", "#ffffff");
    head.setAttribute("stroke-width", "2.5");
    svg.appendChild(head);

    animatedEls.push({path, head, len});
  }

  if (!animate || animatedEls.length === 0) {
    for (const el of animatedEls) {
      const end = el.path.getPointAtLength(el.len);
      el.head.setAttribute("cx", end.x);
      el.head.setAttribute("cy", end.y);
    }
    return;
  }

  const start = performance.now();
  const duration = 750;
  function tick(now) {
    const t = Math.min(1, (now - start) / duration);
    const ease = 1 - Math.pow(1 - t, 3);
    for (const el of animatedEls) {
      el.path.setAttribute("stroke-dasharray", `${el.len}`);
      el.path.setAttribute("stroke-dashoffset", `${el.len * (1 - ease)}`);
      const pt = el.path.getPointAtLength(el.len * ease);
      el.head.setAttribute("cx", pt.x);
      el.head.setAttribute("cy", pt.y);
    }
    if (t < 1) snakeAnimId = requestAnimationFrame(tick);
  }
  snakeAnimId = requestAnimationFrame(tick);
}

function renderOutcome() {
  const box = document.getElementById("outcomeBox");
  const chips = document.getElementById("stepChips");
  const ind = state.intended_snake;
  const r = state.rollout;
  box.className = "outcome-box";

  let lines = [];
  if (ind.status === "uniform") {
    lines.push("<strong>Policy:</strong> Uniform random (not improved yet). Run <em>Evaluate</em> then <em>Improve</em>.");
  } else {
    const seq = ind.actions.map(arrowFor).join(" ");
    lines.push(`<strong>Intended snake from Start:</strong> ${seq || "(none)"} &rarr; ends in <strong>${ind.status}</strong> (s=${ind.states[ind.states.length - 1]}).`);
  }

  chips.innerHTML = "";
  if (r) {
    if (r.outcome === "goal") box.classList.add("outcome-goal");
    else if (r.outcome === "hole") box.classList.add("outcome-hole");
    lines.push(`<strong>Actual env rollout:</strong> <strong>${r.outcome.toUpperCase()}</strong> in ${r.n_steps} steps (return ${r.total_reward.toFixed(2)}).`);
    if (r.eval_summary) {
      const ev = r.eval_summary;
      lines.push(`<strong>${ev.episodes}-episode test:</strong> ${(ev.win_rate * 100).toFixed(0)}% goal, ${(ev.hole_rate * 100).toFixed(0)}% hole, mean return ${ev.mean_return.toFixed(3)}.`);
    }
    r.steps.forEach((st, i) => {
      const c = document.createElement("span");
      c.className = "chip" + (st.slipped ? " slip" : "");
      c.textContent = `${i + 1}: s${st.s} ${arrowFor(st.action)} s${st.s_next}${st.slipped ? " (slip)" : ""}`;
      chips.appendChild(c);
    });
  }
  box.innerHTML = lines.join("<br/>");
}

function renderTimeline() {
  const el = document.getElementById("timeline");
  el.innerHTML = "";
  for (const item of state.timeline) {
    const row = document.createElement("div");
    row.className = "t-item" + (item.idx === state.step_idx ? " active" : "");
    row.onclick = () => previewStep(item.idx);
    const badgeCls = (item.phase === "evaluate" || item.phase === "evaluating")
      ? "tag-eval" : (item.phase === "improve" ? "tag-imp" : "tag-init");
    const detail = item.phase === "evaluating"
      ? `sweep ${item.eval_sweeps} · Δ = ${(item.eval_delta ?? 0).toExponential(2)}`
      : (item.phase === "evaluate"
          ? `done in ${item.eval_sweeps} sweeps · Δ = ${(item.eval_delta ?? 0).toExponential(2)}`
          : (item.phase === "improve"
              ? (item.stable ? "stable (π*)" : `${item.n_flipped} tiles flipped`)
              : "uniform π₀"));
    row.innerHTML = `
      <span><span class="tag ${badgeCls}">${item.phase}</span> R${item.round}</span>
      <span style="color:var(--muted)">${detail}</span>
    `;
    el.appendChild(row);
  }
}

function stopPlayEval() {
  if (evalPlayTimer) { clearInterval(evalPlayTimer); evalPlayTimer = null; }
  document.getElementById("playEvalBtn").textContent = "Play Eval";
}

function togglePlayEval() {
  if (evalPlayTimer) { stopPlayEval(); return; }
  document.getElementById("playEvalBtn").textContent = "Pause Eval";
  evalPlayTimer = setInterval(async () => {
    if (!state || state.next_phase !== "evaluate") { stopPlayEval(); return; }
    await stepEvalSweep(1);
    if (!state || state.next_phase !== "evaluate") stopPlayEval();
  }, 160);
}

async function loadEnv() {
  stopPlayEval();
  state = await api("/api/load", {
    env: document.getElementById("envSelect").value,
    gamma: parseFloat(document.getElementById("gammaInput").value),
    eval_tol: parseFloat(document.getElementById("tolInput").value),
  });
  render(true);
}

async function stepEvalSweep(count = 1) {
  state = await api("/api/eval_sweep", {count});
  render(false);
}

async function stepPhase() {
  stopPlayEval();
  state = await api("/api/step_phase", {});
  render(true);
}

async function stepRound() {
  stopPlayEval();
  state = await api("/api/step_round", {});
  render(true);
}

async function convergeAll() {
  stopPlayEval();
  state = await api("/api/converge", {});
  state = await api("/api/rollout", {episodes: 100});
  render(true);
}

async function runRollout() {
  stopPlayEval();
  state = await api("/api/rollout", {episodes: 100});
  render(true);
}

async function previewStep(idx) {
  stopPlayEval();
  state = await api(`/api/state?step=${idx}`);
  render(false);
}

window.addEventListener("resize", () => drawSnakes(false));
api("/api/state").then(s => { state = s; render(true); });
</script>
</body>
</html>
"""


def make_handler(session: PolicyIterationSession):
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
                    step = int(qs["step"][0]) if "step" in qs else None
                    self._send_json(session.snapshot(step))
                else:
                    self._send_json({"error": "not found"}, status=404)

        def do_POST(self):
            body = self._read_json()
            with session.lock:
                if self.path == "/api/load":
                    self._send_json(session.load(
                        body.get("env", session.env_name),
                        body.get("gamma", session.gamma),
                        body.get("eval_tol", session.eval_tol),
                    ))
                elif self.path == "/api/eval_sweep":
                    self._send_json(session.step_eval_sweep(int(body.get("count", 1))))
                elif self.path == "/api/step_phase":
                    self._send_json(session.step_phase())
                elif self.path == "/api/step_round":
                    self._send_json(session.step_round())
                elif self.path == "/api/converge":
                    self._send_json(session.converge())
                elif self.path == "/api/rollout":
                    self._send_json(session.run_rollout(int(body.get("episodes", 100))))
                else:
                    self._send_json({"error": "not found"}, status=404)

    return Handler


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="frozen_lake_det")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    session = PolicyIterationSession(env_name=args.env, gamma=args.gamma, eval_tol=args.tol)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(session))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Policy Iteration UI running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()


if __name__ == "__main__":
    main()
