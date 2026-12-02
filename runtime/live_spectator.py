"""Lightweight live web spectator dashboard for minetrce embodied runs."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Minetrce Live Spectator</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --amber: #d29922;
    --red: #f85149;
    --purple: #bc8cff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 16px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 14px;
  }
  .title { font-size: 18px; font-weight: 700; display: flex; gap: 10px; align-items: center; }
  .badge {
    font-size: 12px;
    padding: 3px 8px;
    border-radius: 999px;
    background: #1f6feb33;
    color: var(--accent);
    border: 1px solid #1f6feb66;
  }
  .badge.think { background: #bc8cff33; color: var(--purple); border-color: #bc8cff66; }
  .badge.ok { background: #3fb95022; color: var(--green); border-color: #3fb95066; }
  .badge.warn { background: #d2992222; color: var(--amber); border-color: #d2992266; }
  .grid {
    display: grid;
    grid-template-columns: 380px 1fr;
    gap: 14px;
  }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
    margin-bottom: 14px;
  }
  .card h3 {
    margin: 0 0 10px 0;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }
  .canvas-row { display: flex; gap: 12px; flex-wrap: wrap; }
  canvas {
    background: #090c10;
    border: 1px solid var(--border);
    border-radius: 6px;
    image-rendering: pixelated;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 8px;
    font-size: 11px;
    color: var(--muted);
  }
  .legend span { display: inline-flex; align-items: center; gap: 4px; }
  .dot { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .milestones { display: flex; gap: 8px; flex-wrap: wrap; }
  .ms-item {
    font-size: 12px;
    padding: 5px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #0d1117;
    color: var(--muted);
  }
  .ms-item.done { border-color: var(--green); color: var(--green); background: #3fb95018; }
  .bar-row { display: flex; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 12px; }
  .bar-label { width: 130px; color: var(--muted); }
  .bar-track { flex: 1; height: 10px; background: #0d1117; border-radius: 5px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; transition: width 0.12s ease; }
  .bar-val { width: 46px; text-align: right; font-variant-numeric: tabular-nums; }
  .pills { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
  .pill {
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 6px;
    background: #0d1117;
    border: 1px solid var(--border);
    color: var(--text);
  }
  .vitals { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
  .keys { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  .key {
    font-size: 11px;
    font-weight: 600;
    padding: 4px 8px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: #0d1117;
    color: var(--muted);
  }
  .key.on { background: #1f6feb44; border-color: var(--accent); color: #fff; }
  .hotbar { display: grid; grid-template-columns: repeat(9, 1fr); gap: 4px; margin-top: 8px; }
  .slot {
    font-size: 10px;
    padding: 5px 3px;
    text-align: center;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: #0d1117;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .slot.sel { border-color: var(--amber); background: #d2992222; }
  .log-box {
    max-height: 150px;
    overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 11px;
    background: #090c10;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px;
    line-height: 1.5;
  }
  .cmd-row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .cmd-btn {
    font-size: 11px;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #0d1117;
    color: var(--text);
    cursor: pointer;
  }
  .cmd-btn:hover { border-color: var(--accent); color: var(--accent); }
  .cmd-btn.active { background: #1f6feb44; border-color: var(--accent); color: #fff; }
  .cmd-input {
    flex: 1;
    min-width: 140px;
    font-size: 12px;
    padding: 5px 8px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #090c10;
    color: var(--text);
  }
</style>
</head>
<body>
<header>
  <div class="title">
    <span>Minetrce Live Spectator</span>
    <span id="stageBadge" class="badge">waiting</span>
    <span id="thinkBadge" class="badge">System 1</span>
  </div>
  <div id="perfInfo" style="font-size:12px;color:var(--muted);">Tick: 0 | Latency: -- ms</div>
</header>

<div class="grid">
  <div>
    <div class="card">
      <h3>Egocentric Voxels (15x15) & Entities</h3>
      <div class="canvas-row">
        <canvas id="voxelCanvas" width="270" height="270"></canvas>
      </div>
      <div class="legend">
        <span><i class="dot" style="background:#161b22"></i>Air</span>
        <span><i class="dot" style="background:#7d8590"></i>Stone</span>
        <span><i class="dot" style="background:#3fb950"></i>Grass/Leaves</span>
        <span><i class="dot" style="background:#a371f7"></i>Wood</span>
        <span><i class="dot" style="background:#58a6ff"></i>Ore</span>
        <span><i class="dot" style="background:#1f6feb"></i>Water</span>
        <span><i class="dot" style="background:#f85149"></i>Hostile</span>
      </div>
    </div>
    <div class="card">
      <h3>8-Chunk Surface Radar (32x32)</h3>
      <canvas id="radarCanvas" width="256" height="256"></canvas>
    </div>
  </div>

  <div>
    <div class="card">
      <h3>Companion Mode & Social State <span id="socialStateBadge" class="badge">autonomous</span></h3>
      <div class="cmd-row">
        <button class="cmd-btn" onclick="sendCmd('auto')">Auto</button>
        <button class="cmd-btn" onclick="sendCmd('follow')">Follow</button>
        <button class="cmd-btn" onclick="sendCmd('chop')">Chop</button>
        <button class="cmd-btn" onclick="sendCmd('mine')">Mine</button>
        <button class="cmd-btn" onclick="sendCmd('build')">Build</button>
        <button class="cmd-btn" onclick="sendCmd('stay')">Stay</button>
        <input id="cmdText" class="cmd-input" placeholder="Optional note or mode..." onkeydown="if(event.key==='Enter') sendTextCmd();" />
        <button class="cmd-btn" onclick="sendTextCmd()">Send</button>
      </div>
    </div>

    <div class="card">
      <h3>Long-Horizon Milestones</h3>
      <div id="milestones" class="milestones"></div>
    </div>

    <div class="card">
      <h3>Skill-MoE Routing (4 Experts)</h3>
      <div id="moeBars"></div>
    </div>

    <div class="card">
      <h3>Native Brain Telemetry & Thought Chain</h3>
      <div style="font-size:12px;color:var(--muted);margin-bottom:6px;">
        Goal: <strong id="goalText" style="color:var(--text);">--</strong> |
        Predicted Ore Y: <strong id="oreYText" style="color:var(--accent);">--</strong>
      </div>
      <div id="thoughtPills" class="pills"></div>
    </div>

    <div class="card">
      <h3>Vitals, Controls & Hotbar</h3>
      <div class="vitals">
        <div>
          <div class="bar-row">
            <span class="bar-label" style="width:60px;">Health</span>
            <div class="bar-track"><div id="hpBar" class="bar-fill" style="background:var(--red);width:100%"></div></div>
            <span id="hpVal" class="bar-val">20</span>
          </div>
          <div class="bar-row">
            <span class="bar-label" style="width:60px;">Food</span>
            <div class="bar-track"><div id="foodBar" class="bar-fill" style="background:var(--amber);width:100%"></div></div>
            <span id="foodVal" class="bar-val">20</span>
          </div>
        </div>
        <div id="posText" style="font-size:12px;color:var(--muted);line-height:1.6;">
          XYZ: --<br/>Yaw/Pitch: --
        </div>
      </div>
      <div id="actionKeys" class="keys"></div>
      <div id="hotbar" class="hotbar"></div>
    </div>

    <div class="card">
      <h3>Live Events & DAgger Log</h3>
      <div id="eventLog" class="log-box">Waiting for telemetry...</div>
    </div>
  </div>
</div>

<script>
const VOX_COLORS = {
  0: '#090c10', // air
  1: '#6e7681', // stone / solid
  2: '#2ea043', // grass / dirt / leaves
  3: '#9e6a03', // wood / logs
  4: '#58a6ff', // ore
  5: '#1f6feb', // water
  6: '#da3633', // lava / hazard
  7: '#bc8cff', // redstone / functional
  8: '#21262d', // occluded
};

function drawVoxels(grid, yawDeg, entities) {
  const c = document.getElementById('voxelCanvas');
  const ctx = c.getContext('2d');
  const n = 15, cell = c.width / n;
  ctx.clearRect(0, 0, c.width, c.height);
  if (grid && grid.length === n) {
    for (let z = 0; z < n; z++) {
      for (let x = 0; x < n; x++) {
        ctx.fillStyle = VOX_COLORS[grid[z][x]] || '#6e7681';
        ctx.fillRect(x * cell, z * cell, cell - 1, cell - 1);
      }
    }
  }
  // Entities
  if (entities) {
    for (const e of entities) {
      const ex = (7 + e.dx + 0.5) * cell;
      const ez = (7 + e.dz + 0.5) * cell;
      if (ex >= 0 && ex <= c.width && ez >= 0 && ez <= c.height) {
        ctx.fillStyle = e.hostile ? '#f85149' : '#3fb950';
        ctx.beginPath();
        ctx.arc(ex, ez, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  // Bot center + yaw arrow
  const cx = 7.5 * cell, cy = 7.5 * cell;
  ctx.fillStyle = '#ffffff';
  ctx.beginPath();
  ctx.arc(cx, cy, 5, 0, Math.PI * 2);
  ctx.fill();
  const rad = (yawDeg || 0) * Math.PI / 180;
  ctx.strokeStyle = '#ffd33d';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx - Math.sin(rad) * 14, cy + Math.cos(rad) * 14);
  ctx.stroke();
}

function drawRadar(radar) {
  const c = document.getElementById('radarCanvas');
  const ctx = c.getContext('2d');
  const n = 32, cell = c.width / n;
  ctx.clearRect(0, 0, c.width, c.height);
  if (!radar || radar.length !== n) return;
  for (let z = 0; z < n; z++) {
    for (let x = 0; x < n; x++) {
      const h = Math.max(0, Math.min(1, radar[z][x]));
      const v = Math.floor(35 + h * 195);
      ctx.fillStyle = `rgb(${Math.floor(v*0.45)}, ${Math.floor(v*0.75)}, ${Math.floor(v*0.55)})`;
      ctx.fillRect(x * cell, z * cell, cell, cell);
    }
  }
  ctx.strokeStyle = '#ffd33d';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(15 * cell, 15 * cell, cell * 2, cell * 2);
}

async function poll() {
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    const s = await res.json();
    if (!s || s.tick === undefined) return;

    document.getElementById('stageBadge').textContent = s.stage || 'running';
    if (s.social_state) {
      document.getElementById('socialStateBadge').textContent = s.social_state;
    }
    const tb = document.getElementById('thinkBadge');
    tb.textContent = s.think_mode ? 'System 2 (Think)' : 'System 1 (Reflex)';
    tb.className = s.think_mode ? 'badge think' : 'badge ok';

    const hz = s.latency_ms > 0 ? (1000 / s.latency_ms).toFixed(1) : '--';
    document.getElementById('perfInfo').textContent =
      `Tick: ${s.tick}/${s.max_ticks || '?'} | Latency: ${(s.latency_ms || 0).toFixed(1)} ms (${hz} Hz) | DAgger: ${s.dagger_count || 0}`;

    drawVoxels(s.voxel_grid, s.yaw, s.entities);
    drawRadar(s.radar_height);

    // Milestones
    const msEl = document.getElementById('milestones');
    msEl.innerHTML = '';
    for (const [k, done] of Object.entries(s.milestones || {})) {
      const d = document.createElement('div');
      d.className = 'ms-item' + (done ? ' done' : '');
      d.textContent = (done ? '[OK] ' : '[ ] ') + k;
      msEl.appendChild(d);
    }

    // MoE Bars
    const moeEl = document.getElementById('moeBars');
    moeEl.innerHTML = '';
    const colors = { activity_survival: '#58a6ff', building: '#3fb950', mechanics_farm: '#d29922', redstone: '#bc8cff' };
    for (const [name, val] of Object.entries(s.routing || {})) {
      const pct = Math.max(0, Math.min(100, val * 100));
      moeEl.innerHTML += `
        <div class="bar-row">
          <span class="bar-label">${name}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${colors[name] || '#58a6ff'}"></div></div>
          <span class="bar-val">${(val * 100).toFixed(1)}%</span>
        </div>`;
    }

    document.getElementById('goalText').textContent = s.goal_text || '--';
    document.getElementById('oreYText').textContent = s.pred_ore_y !== undefined ? s.pred_ore_y.toFixed(1) : '--';

    const tp = document.getElementById('thoughtPills');
    tp.innerHTML = '';
    for (const tok of (s.thought_chain || [])) {
      const sp = document.createElement('span');
      sp.className = 'pill';
      sp.textContent = tok;
      tp.appendChild(sp);
    }

    const hpPct = Math.max(0, Math.min(100, (s.health || 0) * 100));
    const fdPct = Math.max(0, Math.min(100, (s.food || 0) * 100));
    document.getElementById('hpBar').style.width = hpPct + '%';
    document.getElementById('hpVal').textContent = Math.round((s.health || 0) * 20);
    document.getElementById('foodBar').style.width = fdPct + '%';
    document.getElementById('foodVal').textContent = Math.round((s.food || 0) * 20);
    const p = s.pos || [0, 0, 0];
    document.getElementById('posText').innerHTML =
      `XYZ: (${p[0].toFixed(1)}, ${p[1].toFixed(1)}, ${p[2].toFixed(1)})<br/>Yaw: ${(s.yaw || 0).toFixed(1)} | Pitch: ${(s.pitch || 0).toFixed(1)}`;

    const ak = document.getElementById('actionKeys');
    ak.innerHTML = '';
    for (const [k, on] of Object.entries(s.actions || {})) {
      const d = document.createElement('span');
      d.className = 'key' + (on ? ' on' : '');
      d.textContent = k;
      ak.appendChild(d);
    }

    const hb = document.getElementById('hotbar');
    hb.innerHTML = '';
    (s.hotbar || []).forEach((slot, idx) => {
      const d = document.createElement('div');
      d.className = 'slot' + (idx === s.selected_slot ? ' sel' : '');
      d.textContent = slot.name ? `${slot.name} (${slot.count})` : `[${idx}]`;
      hb.appendChild(d);
    });

    const logEl = document.getElementById('eventLog');
    if (s.events && s.events.length) {
      logEl.innerHTML = s.events.slice(-12).reverse().map(e => `<div>${e}</div>`).join('');
    }
  } catch (err) {}
}

async function sendCmd(mode, text = '') {
  try {
    await fetch('/api/command', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode, text }),
    });
  } catch (err) {}
}

function sendTextCmd() {
  const el = document.getElementById('cmdText');
  const txt = (el.value || '').trim();
  if (!txt) return;
  el.value = '';
  sendCmd('', txt);
}

setInterval(poll, 150);
poll();
</script>
</body>
</html>
"""


class LiveSpectatorServer:
    """Thread-safe localhost HTTP dashboard for watching minetrce live."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = int(port)
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {"stage": "initializing", "tick": 0, "events": []}
        self._commands: List[Dict[str, Any]] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def update(self, state: Dict[str, Any]) -> None:
        with self._lock:
            self._state = state

    def push_command(self, cmd: Dict[str, Any]) -> None:
        with self._lock:
            self._commands.append(cmd)

    def pop_commands(self) -> List[Dict[str, Any]]:
        with self._lock:
            out = list(self._commands)
            self._commands.clear()
            return out

    def get_state_json(self) -> bytes:
        with self._lock:
            return json.dumps(self._state).encode("utf-8")

    def start(self) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path.startswith("/api/state"):
                    body = parent.get_state_json()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    body = _HTML_PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)

            def do_POST(self) -> None:
                if self.path.startswith("/api/command"):
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(max(0, length))
                    try:
                        cmd = json.loads(raw.decode("utf-8")) if raw else {}
                        if isinstance(cmd, dict):
                            parent.push_command(cmd)
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(b'{"ok":true}')
                    except Exception:
                        self.send_response(400)
                        self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://{self.host}:{self.port}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
