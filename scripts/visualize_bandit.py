"""Interactive browser UI for stationary & non-stationary k-armed bandits.

    .venv/bin/python scripts/visualize_bandit.py
    .venv/bin/python scripts/visualize_bandit.py --port 8766 --no-browser
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any, Optional
import webbrowser

import numpy as np

from rl_playground.algorithms.tabular.bandit import BanditLearner, GradientBanditLearner, UCBBanditLearner
from rl_playground.core.config import BanditConfig, GradientBanditConfig, UCBBanditConfig
from rl_playground.core.types import Batch, Transition
from rl_playground.envs.bandit import KArmedBandit, NonStationaryBandit


# 20 colors chosen to maximize the smallest pairwise OKLab distance, skipping
# near-black and too-pale shades.
# Ordered so the earliest entries differ most. Shared by agents and arms.
PALETTE = [
    "#2d69ff", "#ff0f00", "#00c300", "#4b4b00", "#ff00ff",
    "#690087", "#f09600", "#b487ff", "#96001e", "#0000d2",
    "#a5692d", "#00871e", "#a500ff", "#87b496", "#d20087",
    "#ff78a5", "#004b78", "#0087a5", "#00b4ff", "#875aa5",
]


def _parse_float_list(raw: Any) -> list[float]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, list):
        return [float(x) for x in raw]
    return [float(tok) for tok in str(raw).replace(",", " ").split() if tok.strip()]


def _make_env(cfg: dict[str, Any], seed: int) -> KArmedBandit:
    means = cfg["means"] if cfg["means"] else None
    k = len(means) if means is not None else int(cfg["k"])
    std = float(cfg["std"])
    if cfg["env_type"] == "nonstationary":
        env = NonStationaryBandit(k=k, means=means, stds=std, drift_std=float(cfg["drift_std"]))
    else:
        env = KArmedBandit(k=k, means=means, stds=std)
    env.reset(seed=seed)
    return env


def _build_agent_specs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    alpha = None if cfg["alpha"] in (None, "", "none") else float(cfg["alpha"])
    init_q = float(cfg["init_q"])
    specs: list[dict[str, Any]] = []
    for eps in cfg["epsilons"]:
        label = "Greedy (ε=0)" if eps == 0.0 else f"ε={eps:g}"
        specs.append({"label": label, "kind": "eps", "param": eps, "alpha": alpha, "init_q": init_q})
    for c_val in cfg["ucb_cs"]:
        specs.append({"label": f"UCB (c={c_val:g})", "kind": "ucb", "param": c_val, "alpha": alpha, "init_q": init_q})
    for g_alpha in cfg.get("grad_alphas", []):
        specs.append({"label": f"Grad (α={g_alpha:g})", "kind": "grad", "param": g_alpha, "alpha": g_alpha, "init_q": 0.0})
    if not specs:
        specs.append({"label": "ε=0.1", "kind": "eps", "param": 0.1, "alpha": alpha, "init_q": init_q})
    for i, spec in enumerate(specs):
        spec["color"] = PALETTE[i % len(PALETTE)]
    return specs


def _make_learner(spec: dict[str, Any], env: KArmedBandit, seed: int):
    if spec["kind"] == "ucb":
        return UCBBanditLearner(
            env.observation_space,
            env.action_space,
            UCBBanditConfig(c=spec["param"], alpha=spec["alpha"], init_q=spec["init_q"]),
            seed=seed,
        )
    if spec["kind"] == "grad":
        return GradientBanditLearner(
            env.observation_space,
            env.action_space,
            GradientBanditConfig(alpha=spec["param"], use_baseline=True),
            seed=seed,
        )
    return BanditLearner(
        env.observation_space,
        env.action_space,
        BanditConfig(epsilon=spec["param"], alpha=spec["alpha"], init_q=spec["init_q"]),
        seed=seed,
    )


def _ucb_scores(learner: UCBBanditLearner) -> list[Optional[float]]:
    t = max(learner.steps + 1, 1)
    out: list[Optional[float]] = []
    for q_val, n_val in zip(learner.q, learner.counts):
        if n_val == 0:
            out.append(None)  # +inf
        else:
            out.append(float(q_val + learner.config.c * np.sqrt(np.log(t) / n_val)))
    return out


class BanditSession:
    """Single shared bandit problem stepped in lockstep across all configured agents."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cfg: dict[str, Any] = {
            "env_type": "stationary",
            "k": 10,
            "std": 1.0,
            "drift_std": 0.05,
            "means": [],
            "alpha": None,
            "init_q": 0.0,
            "epsilons": [0.0, 0.01, 0.1],
            "ucb_cs": [2.0],
            "grad_alphas": [],
            "seed": 0,
        }
        self.reset(self.cfg)

    def reset(self, overrides: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        with self.lock:
            if overrides:
                self.cfg.update(overrides)
            seed = int(self.cfg["seed"])
            self.env = _make_env(self.cfg, seed=seed)
            self.specs = _build_agent_specs(self.cfg)
            self.learners = [_make_learner(spec, self.env, seed=seed + 101 * i) for i, spec in enumerate(self.specs)]
            self.reward_rng = np.random.default_rng(seed + 9999)

            self.t = 0
            assert self.env.means is not None
            self.means_history: list[list[float]] = [self.env.means.tolist()]
            self.optimal_history: list[int] = [int(self.env.optimal_action)]

            self.agent_stats: list[dict[str, Any]] = []
            for _ in self.specs:
                self.agent_stats.append({
                    "last_action": None,
                    "last_reward": None,
                    "cum_reward": 0.0,
                    "cum_optimal": 0,
                    "avg_reward_history": [],
                    "pct_optimal_history": [],
                })
            return self._snapshot()

    def step_many(self, n: int) -> dict[str, Any]:
        n = max(1, min(int(n), 2000))
        with self.lock:
            for _ in range(n):
                assert self.env.means is not None
                opt = int(self.env.optimal_action)
                # Shared reward noise per arm at step t so every agent sees the exact same environment realization
                arm_rewards = [
                    float(self.env.means[a] if self.env.stds[a] == 0.0 else self.reward_rng.normal(self.env.means[a], self.env.stds[a]))
                    for a in range(self.env.k)
                ]

                self.t += 1
                for learner, stats in zip(self.learners, self.agent_stats):
                    action = int(learner.act(0, explore=True).action)
                    reward = arm_rewards[action]
                    batch = Batch.from_transitions([Transition(0, action, reward, 0, False, False)])
                    learner.update(batch)

                    stats["last_action"] = action
                    stats["last_reward"] = reward
                    stats["cum_reward"] += reward
                    if action == opt:
                        stats["cum_optimal"] += 1
                    stats["avg_reward_history"].append(stats["cum_reward"] / self.t)
                    stats["pct_optimal_history"].append(100.0 * stats["cum_optimal"] / self.t)

                if isinstance(self.env, NonStationaryBandit) and self.env.drift_std > 0.0:
                    self.env.means += self.env.rng.normal(0.0, self.env.drift_std, size=self.env.k)
                    self.env.optimal_action = int(np.argmax(self.env.means))

                self.means_history.append(self.env.means.tolist())
                self.optimal_history.append(int(self.env.optimal_action))

            return self._snapshot()

    def benchmark(self, runs: int, steps: int) -> dict[str, Any]:
        runs = max(5, min(int(runs), 500))
        steps = max(20, min(int(steps), 2000))
        with self.lock:
            cfg = dict(self.cfg)
        specs = _build_agent_specs(cfg)
        base_seed = int(cfg["seed"])

        avg_rewards = [np.zeros(steps, dtype=np.float64) for _ in specs]
        pct_optimal = [np.zeros(steps, dtype=np.float64) for _ in specs]

        for r_idx in range(runs):
            run_seed = base_seed + r_idx
            for i, spec in enumerate(specs):
                env = _make_env(cfg, seed=run_seed)
                learner = _make_learner(spec, env, seed=run_seed)
                rewards = np.empty(steps, dtype=np.float64)
                optimal = np.empty(steps, dtype=np.float64)
                for t in range(steps):
                    action = int(learner.act(0, explore=True).action)
                    res = env.step(action)
                    batch = Batch.from_transitions([Transition(0, action, res.reward, 0, False, False)])
                    learner.update(batch)
                    rewards[t] = res.reward
                    optimal[t] = 1.0 if res.info["is_optimal"] else 0.0
                avg_rewards[i] += rewards
                pct_optimal[i] += optimal

        # Downsample if very long so JSON stays snappy
        stride = max(1, steps // 250)
        xs = list(range(1, steps + 1, stride))
        if xs[-1] != steps:
            xs.append(steps)

        series = []
        for i, spec in enumerate(specs):
            r_curve = avg_rewards[i] / runs
            o_curve = 100.0 * (pct_optimal[i] / runs)
            series.append({
                "label": spec["label"],
                "color": spec["color"],
                "avg_reward": [float(r_curve[x - 1]) for x in xs],
                "pct_optimal": [float(o_curve[x - 1]) for x in xs],
                "final_reward": float(r_curve[-1]),
                "final_optimal": float(o_curve[-1]),
            })

        return {"runs": runs, "steps": steps, "xs": xs, "series": series}

    def _snapshot(self) -> dict[str, Any]:
        assert self.env.means is not None
        stride = max(1, len(self.means_history) // 250)
        m_idxs = list(range(0, len(self.means_history), stride))
        if m_idxs[-1] != len(self.means_history) - 1:
            m_idxs.append(len(self.means_history) - 1)

        curve_stride = max(1, self.t // 250) if self.t > 0 else 1
        c_idxs = list(range(0, self.t, curve_stride))
        if self.t > 0 and c_idxs[-1] != self.t - 1:
            c_idxs.append(self.t - 1)

        agents_payload = []
        for spec, learner, stats in zip(self.specs, self.learners, self.agent_stats):
            is_grad = isinstance(learner, GradientBanditLearner)
            ucb = _ucb_scores(learner) if isinstance(learner, UCBBanditLearner) else None
            probs = learner.policy.probs(learner.preferences).tolist() if is_grad else None
            agents_payload.append({
                "label": spec["label"],
                "kind": spec["kind"],
                "color": spec["color"],
                "q": learner.preferences.tolist() if is_grad else learner.q.tolist(),
                "probs": probs,
                "counts": learner.counts.tolist(),
                "ucb": ucb,
                "last_action": stats["last_action"],
                "last_reward": stats["last_reward"],
                "avg_reward": stats["cum_reward"] / self.t if self.t else 0.0,
                "pct_optimal": (100.0 * stats["cum_optimal"] / self.t) if self.t else 0.0,
                "avg_reward_history": [stats["avg_reward_history"][i] for i in c_idxs],
                "pct_optimal_history": [stats["pct_optimal_history"][i] for i in c_idxs],
            })

        return {
            "cfg": self.cfg,
            "t": self.t,
            "k": self.env.k,
            "means": self.env.means.tolist(),
            "stds": self.env.stds.tolist(),
            "optimal_action": int(self.env.optimal_action),
            "means_xs": m_idxs,
            "means_history": [self.means_history[i] for i in m_idxs],
            "curve_xs": [i + 1 for i in c_idxs],
            "agents": agents_payload,
        }


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>k-Armed Bandit Studio · Stationary & Non-Stationary</title>
<style>
  :root {
    --bg: #f3f6fa;
    --surface: #ffffff;
    --tint: #e8eff7;
    --edge: #cbd8e6;
    --ink: #0d2538;
    --muted: #526b82;
    --blue: #0066cc;
    --amber: #e87a1e;
    --green: #137a4b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Avenir Next", "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif;
    background: radial-gradient(circle at 15% 10%, #fafdff 0%, var(--bg) 55%, #e6eef7 100%);
    color: var(--ink);
    min-height: 100vh;
    padding: 20px 24px 36px;
  }
  .shell { max-width: 1320px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 14px; margin-bottom: 16px; border-bottom: 1px solid var(--edge); padding-bottom: 12px;
  }
  h1 { margin: 0; font-size: 25px; letter-spacing: -0.02em; }
  .subtitle { margin: 4px 0 0; color: var(--muted); font-size: 13.5px; }
  .pill {
    display: inline-block; font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.05em; padding: 4px 10px; border-radius: 999px;
    background: var(--tint); color: var(--ink); border: 1px solid var(--edge);
  }
  .pill.nonstat { background: #fff1e5; color: #9c4700; border-color: #f4c298; }
  .card {
    background: var(--surface); border: 1px solid var(--edge);
    border-radius: 14px; padding: 14px 16px; margin-bottom: 16px;
  }
  .controls {
    display: flex; flex-wrap: wrap; gap: 10px 12px; align-items: flex-end;
  }
  label {
    font-size: 11.5px; font-weight: 600; color: var(--muted);
    display: flex; flex-direction: column; gap: 4px;
  }
  select, input[type=number], input[type=text] {
    background: var(--bg); color: var(--ink); border: 1px solid var(--edge);
    border-radius: 8px; padding: 6px 9px; font-size: 13px; font-weight: 500;
  }
  input[type=number] { width: 82px; }
  input.wide { width: 145px; }
  button {
    background: var(--blue); color: #fff; border: 1px solid transparent; border-radius: 8px;
    padding: 7px 13px; font-size: 13px; font-weight: 600; cursor: pointer;
    transition: background 0.14s ease, transform 0.06s ease;
  }
  button:hover { background: #0052a3; }
  button:active { transform: translateY(1px); }
  button.secondary { background: var(--tint); color: var(--ink); border-color: var(--edge); }
  button.secondary:hover { background: #d8e5f3; }
  button.accent { background: var(--amber); }
  button.accent:hover { background: #cc6612; }
  button.green { background: var(--green); }
  button.green:hover { background: #0e603a; }
  .playback {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    justify-content: space-between; margin-top: 12px; padding-top: 12px;
    border-top: 1px solid var(--edge);
  }
  .btn-group { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .grid-2 {
    display: grid; grid-template-columns: minmax(420px, 1.35fr) minmax(340px, 1fr);
    gap: 16px; align-items: start;
  }
  @media (max-width: 980px) { .grid-2 { grid-template-columns: 1fr; } }
  .card-head {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-bottom: 10px;
  }
  .card-head h2 { margin: 0; font-size: 15.5px; }
  .muted { color: var(--muted); font-size: 12.5px; }
  .agent-tabs { display: flex; flex-wrap: wrap; gap: 6px; }
  .tab {
    background: var(--tint); color: var(--ink); border: 1.5px solid var(--edge);
    border-radius: 999px; padding: 4px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
    display: inline-flex; align-items: center; gap: 6px;
  }
  .tab.active { background: var(--ink); color: #fff; border-color: var(--ink); }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  svg.chart { width: 100%; display: block; background: #fbfdff; border: 1px solid #e3ecf5; border-radius: 10px; }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 8px; font-size: 12px; color: var(--muted); }
  .legend-item { display: inline-flex; align-items: center; gap: 5px; }
  .stats-row {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px; margin-top: 10px;
  }
  .stat-box {
    background: var(--bg); border: 1px solid var(--edge); border-radius: 10px; padding: 8px 11px;
  }
  .stat-box .k { font-size: 11px; color: var(--muted); font-weight: 600; }
  .stat-box .v { font-size: 16px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }
  th, td { text-align: right; padding: 6px 8px; border-bottom: 1px solid #e6eef7; font-variant-numeric: tabular-nums; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 11.5px; }
</style>
</head>
<body>
<div class="shell">
  <header>
    <div>
      <h1>k-Armed Bandit Studio</h1>
      <p class="subtitle">Inspect true arm reward distributions q*(a) ± σ, live agent estimates Q(a), UCB bounds, gradient-bandit policies π(a), and drift in stationary vs. non-stationary bandits.</p>
    </div>
    <span id="envBadge" class="pill">Stationary</span>
  </header>

  <section class="card">
    <div class="controls">
      <label>Environment
        <select id="envType">
          <option value="stationary">Stationary (KArmedBandit)</option>
          <option value="nonstationary">Non-Stationary (Random Walk)</option>
        </select>
      </label>
      <label>Arms (k)
        <input id="kInput" type="number" min="2" max="16" value="10" />
      </label>
      <label>Reward std (σ)
        <input id="stdInput" type="number" min="0" max="5" step="0.1" value="1.0" />
      </label>
      <label id="driftWrap">Drift std
        <input id="driftInput" type="number" min="0" max="1" step="0.01" value="0.05" />
      </label>
      <label>Update α (blank = 1/N)
        <input id="alphaInput" type="text" class="wide" style="width:110px" placeholder="1/N(a)" />
      </label>
      <label>Init Q₀
        <input id="initQInput" type="number" step="0.5" value="0.0" />
      </label>
      <label>Epsilons
        <input id="epsInput" type="text" class="wide" value="0, 0.01, 0.1" />
      </label>
      <label>UCB c values
        <input id="ucbInput" type="text" class="wide" style="width:105px" value="2.0" />
      </label>
      <label>Gradient α values
        <input id="gradInput" type="text" class="wide" style="width:105px" placeholder="e.g. 0.1, 0.4" value="" />
      </label>
      <label>Seed
        <input id="seedInput" type="number" value="0" style="width:70px" />
      </label>
      <button id="applyBtn">Apply &amp; Reset</button>
    </div>

    <div class="playback">
      <div class="btn-group">
        <button id="step1" class="secondary">Step 1</button>
        <button id="step10" class="secondary">Step 10</button>
        <button id="step50" class="secondary">Step 50</button>
        <button id="playBtn" class="accent">Play</button>
        <span class="muted" style="margin-left:8px">Step <strong id="stepCount" style="color:var(--ink)">0</strong> · Optimal arm: <strong id="optArm" style="color:var(--green)">a0</strong></span>
      </div>
      <div class="btn-group">
        <button id="benchBtn" class="green">Run 100-Run Benchmark (500 steps)</button>
        <span id="benchStatus" class="muted"></span>
      </div>
    </div>
  </section>

  <div class="grid-2">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>Environment &amp; Agent Estimates</h2>
          <div class="muted" id="armsLegend"></div>
        </div>
        <div id="agentTabs" class="agent-tabs"></div>
      </div>
      <svg id="armsSvg" class="chart" viewBox="0 0 740 310" height="310"></svg>
      <div id="armStats" class="stats-row"></div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>True Arm Means q*(a) Over Time</h2>
          <div class="muted">Watch optimal arm switch when non-stationary drift is active</div>
        </div>
      </div>
      <svg id="driftSvg" class="chart" viewBox="0 0 520 310" height="310"></svg>
      <div id="driftLegend" class="legend"></div>
    </section>
  </div>

  <div class="grid-2">
    <section class="card">
      <div class="card-head">
        <h2 id="rewardTitle">Average Reward (Single Run)</h2>
        <span class="muted" id="curveModeHint">Cumulative mean reward on this bandit instance</span>
      </div>
      <svg id="rewardSvg" class="chart" viewBox="0 0 620 240" height="240"></svg>
      <div id="rewardLegend" class="legend"></div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2 id="optTitle">% Optimal Action (Single Run)</h2>
        <span class="muted">Share of pulls matching the current optimal arm</span>
      </div>
      <svg id="optSvg" class="chart" viewBox="0 0 620 240" height="240"></svg>
      <table id="summaryTable">
        <thead><tr><th>Agent</th><th>Avg Reward</th><th>% Optimal</th><th>Last Pull</th></tr></thead>
        <tbody></tbody>
      </table>
    </section>
  </div>
</div>

<script>
const ARM_COLORS = __PALETTE__;

let state = null;
let selectedAgent = 0;
let playing = false;
let playTimer = null;
let benchData = null;

async function post(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  return res.json();
}

function readConfig() {
  const alphaRaw = document.getElementById("alphaInput").value.trim();
  return {
    env_type: document.getElementById("envType").value,
    k: Number(document.getElementById("kInput").value),
    std: Number(document.getElementById("stdInput").value),
    drift_std: Number(document.getElementById("driftInput").value),
    alpha: alphaRaw === "" ? null : Number(alphaRaw),
    init_q: Number(document.getElementById("initQInput").value),
    epsilons: document.getElementById("epsInput").value,
    ucb_cs: document.getElementById("ucbInput").value,
    grad_alphas: document.getElementById("gradInput").value,
    seed: Number(document.getElementById("seedInput").value),
  };
}

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== null) node.textContent = text;
  return node;
}

function renderArms() {
  const svg = document.getElementById("armsSvg");
  svg.innerHTML = "";
  const agent = state.agents[Math.min(selectedAgent, state.agents.length - 1)];
  // Gradient agents learn preferences H(a), which are not on the reward scale, so show π(a) instead.
  const isGrad = agent.probs !== null;
  const W = 740, H = 310, padL = 46, padR = isGrad ? 44 : 16, padT = 22, padB = 52;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  document.getElementById("armsLegend").textContent =
    "Shaded band = true q*(a) ± 1σ · Thick bar = true q*(a) · " +
    (isGrad ? "Column = policy π(a), right axis" : "Diamond = agent Q(a) · Cap = UCB bound");

  const k = state.k;
  const means = state.means;
  const stds = state.stds;

  const vals = isGrad ? [...means] : [...means, ...agent.q];
  for (let a = 0; a < k; a++) {
    vals.push(means[a] + stds[a], means[a] - stds[a]);
    if (agent.ucb && agent.ucb[a] !== null && isFinite(agent.ucb[a])) vals.push(agent.ucb[a]);
  }
  if (agent.last_reward !== null) vals.push(agent.last_reward);

  let yMin = Math.min(...vals, -1.5), yMax = Math.max(...vals, 1.5);
  const margin = Math.max((yMax - yMin) * 0.12, 0.4);
  yMin -= margin; yMax += margin;
  const yOf = v => padT + (yMax - v) / (yMax - yMin) * plotH;

  // Grid & y-axis
  for (let i = 0; i <= 4; i++) {
    const v = yMin + (yMax - yMin) * (i / 4);
    const y = yOf(v);
    svg.appendChild(el("line", { x1: padL, x2: W - padR, y1: y, y2: y, stroke: "#e5edf5", "stroke-width": 1 }));
    svg.appendChild(el("text", { x: padL - 6, y: y + 4, "text-anchor": "end", "font-size": 10.5, fill: "#64748b" }, v.toFixed(1)));
    if (isGrad) {
      svg.appendChild(el("text", { x: W - padR + 6, y: y + 4, "font-size": 10.5, fill: agent.color }, `${i * 25}%`));
    }
  }
  if (yMin < 0 && yMax > 0) {
    svg.appendChild(el("line", { x1: padL, x2: W - padR, y1: yOf(0), y2: yOf(0), stroke: "#b7c9dc", "stroke-dasharray": "4,3" }));
  }

  const maxCount = Math.max(1, ...agent.counts);
  const slotW = plotW / k;

  for (let a = 0; a < k; a++) {
    const cx = padL + slotW * (a + 0.5);
    const isOpt = a === state.optimal_action;
    const isLast = a === agent.last_action;

    // Highlight last pulled arm column
    if (isLast) {
      svg.appendChild(el("rect", {
        x: padL + slotW * a + 3, y: padT, width: slotW - 6, height: plotH,
        rx: 6, fill: "#fff7ed", stroke: "#fdba74", "stroke-width": 1
      }));
    }

    // Gradient agent policy π(a), 0-100% of plot height
    if (isGrad) {
      const piH = agent.probs[a] * plotH;
      const piW = slotW * 0.76;
      svg.appendChild(el("rect", {
        x: cx - piW / 2, y: padT + plotH - piH, width: piW, height: piH,
        fill: agent.color, opacity: 0.3
      }));
      svg.appendChild(el("text", {
        x: cx, y: padT - 7, "text-anchor": "middle", "font-size": 10, "font-weight": 700, fill: agent.color
      }, `${(100 * agent.probs[a]).toFixed(1)}%`));
    }

    // True reward distribution q*(a) +/- 1 std
    const yTop = yOf(means[a] + stds[a]);
    const yBot = yOf(means[a] - stds[a]);
    const bandW = Math.min(28, slotW * 0.44);
    svg.appendChild(el("rect", {
      x: cx - bandW / 2, y: yTop, width: bandW, height: Math.max(2, yBot - yTop),
      rx: 6, fill: isOpt ? "rgba(19, 122, 75, 0.18)" : "rgba(0, 102, 204, 0.12)",
      stroke: isOpt ? "#137a4b" : "#93b4d4", "stroke-width": isOpt ? 1.5 : 1
    }));

    // True mean bar q*(a)
    const yMean = yOf(means[a]);
    svg.appendChild(el("line", {
      x1: cx - bandW * 0.65, x2: cx + bandW * 0.65, y1: yMean, y2: yMean,
      stroke: isOpt ? "#137a4b" : "#0d2538", "stroke-width": 3, "stroke-linecap": "round"
    }));

    // UCB upper confidence cap
    if (agent.ucb) {
      const yQ = yOf(agent.q[a]);
      const uVal = agent.ucb[a];
      const yU = uVal === null ? padT + 4 : yOf(uVal);
      svg.appendChild(el("line", {
        x1: cx, x2: cx, y1: yQ, y2: yU,
        stroke: agent.color, "stroke-width": 1.8, "stroke-dasharray": "3,2"
      }));
      svg.appendChild(el("line", {
        x1: cx - 7, x2: cx + 7, y1: yU, y2: yU,
        stroke: agent.color, "stroke-width": 2.2
      }));
      if (uVal === null) {
        svg.appendChild(el("text", { x: cx, y: padT + 14, "text-anchor": "middle", "font-size": 10, fill: agent.color, "font-weight": 700 }, "∞"));
      }
    }

    // Agent Q(a) diamond
    if (!isGrad) {
      const yQ = yOf(agent.q[a]);
      svg.appendChild(el("polygon", {
        points: `${cx},${yQ - 6} ${cx + 6},${yQ} ${cx},${yQ + 6} ${cx - 6},${yQ}`,
        fill: agent.color, stroke: "#fff", "stroke-width": 1.3
      }));
    }

    // Last observed reward dot
    if (isLast && agent.last_reward !== null) {
      svg.appendChild(el("circle", {
        cx, cy: yOf(agent.last_reward), r: 4.5,
        fill: "#e87a1e", stroke: "#fff", "stroke-width": 1.4
      }));
    }

    // Pull count mini-bar at bottom
    const barMaxH = 22;
    const barH = (agent.counts[a] / maxCount) * barMaxH;
    svg.appendChild(el("rect", {
      x: cx - bandW * 0.45, y: H - 24 - barH, width: bandW * 0.9, height: barH,
      rx: 2, fill: agent.color, opacity: 0.72
    }));

    svg.appendChild(el("text", {
      x: cx, y: H - 10, "text-anchor": "middle", "font-size": 11,
      "font-weight": isOpt ? 700 : 500, fill: isOpt ? "#137a4b" : "#334155"
    }, isOpt ? `a${a}★` : `a${a}`));
    svg.appendChild(el("text", {
      x: cx, y: H - 27 - barH, "text-anchor": "middle", "font-size": 9.5, fill: "#64748b"
    }, agent.counts[a] > 0 ? agent.counts[a] : ""));
  }

  // Stats strip for selected agent
  const box = document.getElementById("armStats");
  box.innerHTML = `
    <div class="stat-box"><div class="k">Inspecting</div><div class="v" style="color:${agent.color}">${agent.label}</div></div>
    <div class="stat-box"><div class="k">Avg Reward</div><div class="v">${agent.avg_reward.toFixed(3)}</div></div>
    <div class="stat-box"><div class="k">% Optimal</div><div class="v">${agent.pct_optimal.toFixed(1)}%</div></div>
    <div class="stat-box"><div class="k">Last Action / Reward</div><div class="v">${agent.last_action === null ? "—" : `a${agent.last_action} (${agent.last_reward.toFixed(2)})`}</div></div>
  `;
}

function renderLineChart(svgId, xs, seriesList, yLabel, fixedRange = null) {
  const svg = document.getElementById(svgId);
  svg.innerHTML = "";
  const W = Number(svg.getAttribute("viewBox").split(" ")[2]);
  const H = Number(svg.getAttribute("viewBox").split(" ")[3]);
  const padL = 44, padR = 14, padT = 16, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  if (!xs.length) {
    svg.appendChild(el("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#94a3b8", "font-size": 13 }, "Press Step or Play to begin"));
    return;
  }

  let yMin, yMax;
  if (fixedRange) {
    [yMin, yMax] = fixedRange;
  } else {
    const allY = seriesList.flatMap(s => s.ys);
    yMin = Math.min(...allY); yMax = Math.max(...allY);
    const pad = Math.max((yMax - yMin) * 0.12, 0.25);
    yMin -= pad; yMax += pad;
  }
  const xMin = xs[0], xMax = Math.max(xs[xs.length - 1], xMin + 1);
  const xOf = x => padL + ((x - xMin) / (xMax - xMin)) * plotW;
  const yOf = y => padT + ((yMax - y) / (yMax - yMin)) * plotH;

  for (let i = 0; i <= 4; i++) {
    const v = yMin + (yMax - yMin) * (i / 4);
    const y = yOf(v);
    svg.appendChild(el("line", { x1: padL, x2: W - padR, y1: y, y2: y, stroke: "#e5edf5" }));
    svg.appendChild(el("text", { x: padL - 6, y: y + 4, "text-anchor": "end", "font-size": 10, fill: "#64748b" }, fixedRange ? `${Math.round(v)}%` : v.toFixed(2)));
  }

  for (const s of seriesList) {
    if (s.ys.length < 2) {
      svg.appendChild(el("circle", { cx: xOf(xs[0]), cy: yOf(s.ys[0]), r: 3.5, fill: s.color }));
      continue;
    }
    const pts = xs.map((x, i) => `${xOf(x).toFixed(1)},${yOf(s.ys[i]).toFixed(1)}`).join(" ");
    svg.appendChild(el("polyline", {
      points: pts, fill: "none", stroke: s.color,
      "stroke-width": s.width || 2.1, "stroke-linejoin": "round", opacity: s.opacity || 0.95
    }));
  }

  svg.appendChild(el("text", { x: padL, y: H - 6, "font-size": 10, fill: "#64748b" }, `t=${xMin}`));
  svg.appendChild(el("text", { x: W - padR, y: H - 6, "text-anchor": "end", "font-size": 10, fill: "#64748b" }, `t=${xMax}`));
}

function renderDrift() {
  const series = [];
  for (let a = 0; a < state.k; a++) {
    series.push({
      label: `a${a}`,
      color: ARM_COLORS[a % ARM_COLORS.length],
      ys: state.means_history.map(row => row[a]),
      width: a === state.optimal_action ? 2.8 : 1.5,
      opacity: a === state.optimal_action ? 1.0 : 0.65,
    });
  }
  renderLineChart("driftSvg", state.means_xs, series, "q*(a)");
  const leg = document.getElementById("driftLegend");
  leg.innerHTML = series.map((s, a) =>
    `<span class="legend-item"><span class="dot" style="background:${s.color}"></span>${a === state.optimal_action ? `<strong>a${a}★</strong>` : `a${a}`}</span>`
  ).join("");
}

function renderCurves() {
  const useBench = benchData !== null;
  document.getElementById("rewardTitle").textContent = useBench
    ? `Average Reward (${benchData.runs}-Run Benchmark)` : "Average Reward (Single Run)";
  document.getElementById("optTitle").textContent = useBench
    ? `% Optimal Action (${benchData.runs}-Run Benchmark)` : "% Optimal Action (Single Run)";
  document.getElementById("curveModeHint").textContent = useBench
    ? `Averaged over ${benchData.runs} independent bandit problems`
    : "Cumulative mean reward on this bandit instance";

  const xs = useBench ? benchData.xs : state.curve_xs;
  const rSeries = (useBench ? benchData.series : state.agents).map(a => ({
    label: a.label, color: a.color, ys: useBench ? a.avg_reward : a.avg_reward_history,
  }));
  const oSeries = (useBench ? benchData.series : state.agents).map(a => ({
    label: a.label, color: a.color, ys: useBench ? a.pct_optimal : a.pct_optimal_history,
  }));

  renderLineChart("rewardSvg", xs, rSeries, "Reward");
  renderLineChart("optSvg", xs, oSeries, "% Optimal", [0, 100]);

  document.getElementById("rewardLegend").innerHTML = rSeries.map(s =>
    `<span class="legend-item"><span class="dot" style="background:${s.color}"></span>${s.label}</span>`
  ).join("");

  const tbody = document.querySelector("#summaryTable tbody");
  tbody.innerHTML = state.agents.map((a, idx) => {
    const b = useBench ? benchData.series[idx] : null;
    const avgR = b ? b.final_reward : a.avg_reward;
    const pctO = b ? b.final_optimal : a.pct_optimal;
    return `<tr>
      <td><span class="dot" style="background:${a.color};margin-right:6px"></span>${a.label}</td>
      <td>${avgR.toFixed(3)}</td>
      <td>${pctO.toFixed(1)}%</td>
      <td>${a.last_action === null ? "—" : `a${a.last_action}`}</td>
    </tr>`;
  }).join("");
}

function renderAll() {
  const isNonStat = state.cfg.env_type === "nonstationary";
  const badge = document.getElementById("envBadge");
  badge.textContent = isNonStat ? `Non-Stationary (drift=${state.cfg.drift_std})` : "Stationary";
  badge.className = isNonStat ? "pill nonstat" : "pill";
  document.getElementById("driftWrap").style.opacity = isNonStat ? "1" : "0.45";

  document.getElementById("stepCount").textContent = state.t;
  document.getElementById("optArm").textContent = `a${state.optimal_action} (${state.means[state.optimal_action].toFixed(2)})`;

  const tabs = document.getElementById("agentTabs");
  if (selectedAgent >= state.agents.length) selectedAgent = 0;
  tabs.innerHTML = state.agents.map((a, i) =>
    `<button class="tab ${i === selectedAgent ? "active" : ""}" data-idx="${i}">
      <span class="dot" style="background:${a.color}"></span>${a.label}
    </button>`
  ).join("");
  tabs.querySelectorAll(".tab").forEach(btn => {
    btn.onclick = () => { selectedAgent = Number(btn.dataset.idx); renderAll(); };
  });

  renderArms();
  renderDrift();
  renderCurves();
}

function stopPlay() {
  playing = false;
  if (playTimer) clearTimeout(playTimer);
  playTimer = null;
  document.getElementById("playBtn").textContent = "Play";
}

async function tickPlay() {
  if (!playing) return;
  benchData = null;
  state = await post("/api/step", { n: 5 });
  renderAll();
  if (playing) playTimer = setTimeout(tickPlay, 120);
}

document.getElementById("applyBtn").onclick = async () => {
  stopPlay();
  benchData = null;
  document.getElementById("benchStatus").textContent = "";
  state = await post("/api/reset", readConfig());
  renderAll();
};
document.getElementById("envType").onchange = () => {
  const isNonStat = document.getElementById("envType").value === "nonstationary";
  document.getElementById("driftWrap").style.opacity = isNonStat ? "1" : "0.45";
  if (isNonStat && document.getElementById("alphaInput").value.trim() === "") {
    document.getElementById("alphaInput").value = "0.1";
  }
};
document.getElementById("step1").onclick = async () => { stopPlay(); benchData = null; state = await post("/api/step", { n: 1 }); renderAll(); };
document.getElementById("step10").onclick = async () => { stopPlay(); benchData = null; state = await post("/api/step", { n: 10 }); renderAll(); };
document.getElementById("step50").onclick = async () => { stopPlay(); benchData = null; state = await post("/api/step", { n: 50 }); renderAll(); };
document.getElementById("playBtn").onclick = () => {
  if (playing) { stopPlay(); return; }
  playing = true;
  document.getElementById("playBtn").textContent = "Pause";
  tickPlay();
};
document.getElementById("benchBtn").onclick = async () => {
  stopPlay();
  const status = document.getElementById("benchStatus");
  status.textContent = "Running 100 runs...";
  benchData = await post("/api/benchmark", { runs: 100, steps: 500 });
  status.textContent = "Done!";
  renderCurves();
};

(async () => {
  state = await (await fetch("/api/state")).json();
  renderAll();
})();
</script>
</body>
</html>
"""


def make_handler(session: BanditSession):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length == 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML.replace("__PALETTE__", json.dumps(PALETTE)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/state":
                with session.lock:
                    snap = session._snapshot()
                self._send_json(snap)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            body = self._read_json()
            if self.path == "/api/reset":
                overrides = {
                    "env_type": body.get("env_type", "stationary"),
                    "k": max(2, min(16, int(body.get("k", 10)))),
                    "std": max(0.0, float(body.get("std", 1.0))),
                    "drift_std": max(0.0, float(body.get("drift_std", 0.05))),
                    "means": _parse_float_list(body.get("means")),
                    "alpha": body.get("alpha"),
                    "init_q": float(body.get("init_q", 0.0)),
                    "epsilons": _parse_float_list(body.get("epsilons", [0.0, 0.01, 0.1])),
                    "ucb_cs": _parse_float_list(body.get("ucb_cs", [2.0])),
                    "grad_alphas": _parse_float_list(body.get("grad_alphas", [])),
                    "seed": int(body.get("seed", 0)),
                }
                self._send_json(session.reset(overrides))
            elif self.path == "/api/step":
                self._send_json(session.step_many(int(body.get("n", 1))))
            elif self.path == "/api/benchmark":
                self._send_json(session.benchmark(int(body.get("runs", 100)), int(body.get("steps", 500))))
            else:
                self.send_error(404)

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)

    session = BanditSession()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    url = f"http://{args.host}:{args.port}/"
    print(f"Bandit Studio running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
