#!/usr/bin/env python3
"""
Universal Production Router Control Panel (Port 8788).
Hardware-agnostic web GUI for llama-server / bel-server systemd routers & models.ini.
"""
import datetime
import json
import shutil
import signal
import subprocess
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import hw_detect as hw

ROOT_DIR = Path(__file__).resolve().parent
SNAPSHOT_DIR = ROOT_DIR / "snapshots"
TUNED_PATH = ROOT_DIR / "tuned_tiers.json"
UI_PORT = 8788

CFG = hw.load_config()
INI_PATH = Path(hw.expand(CFG["ini_path"]))
SERVICE_NAME = CFG["service_name"]
SERVICE_PATH = Path.home() / ".config/systemd/user" / SERVICE_NAME
ROUTER_URL = f"http://{CFG['router_host']}:{CFG['router_port']}"


def http_json(path, payload=None, timeout=15):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{ROUTER_URL}{path}", data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def service_status():
    try:
        return subprocess.run(["systemctl", "--user", "is-active", SERVICE_NAME], capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:
        return "unavailable"


def router_models():
    try:
        return [{"id": m.get("id"), "status": m.get("status", {}).get("value", "unknown")} for m in http_json("/models", timeout=3).get("data", [])]
    except Exception:
        return []


def resolve_plan(req):
    gpus = hw.detect_gpus()
    topos = hw.recommend_topologies(gpus)
    engine = req.get("engine", "betelgeuse")
    binary = hw.expand(CFG["binaries"].get(engine) or CFG["binaries"].get("stock") or "")
    caps = hw.probe_binary_caps(binary)
    ctx = max(4096, int(req.get("ctx") or 131072))

    model_id = req.get("model_id", next(iter(CFG["models"].keys()), "default-model"))
    md = CFG["models"].get(model_id, {})
    model_path = hw.expand(req.get("custom_model") or md.get("model", ""))
    lora_path = hw.expand(req.get("custom_lora") if req.get("custom_model") else md.get("lora", ""))
    mmproj_path = hw.expand(md.get("mmproj", ""))

    use_host_kv = ctx >= 524288 and caps["kv_host"]
    topo_key = "primary_only" if (use_host_kv or "multi_best_first" not in topos) else "multi_best_first"
    topo = topos.get(topo_key, {"cuda_env": "", "order": []})
    kv = "q4_0" if use_host_kv else "q8_0"

    ncmoe = 26 if ctx >= 524288 else (18 if ctx >= 262144 else (12 if ctx >= 131072 else (8 if ctx >= 65536 else 2)))
    cache = (2048 if ctx >= 131072 else (1536 if ctx >= 65536 else 0)) if (req.get("moe_cache", True) and caps["moe_cache"]) else 0
    pub = (2048 if use_host_kv else 1024) if caps["prefill_ubatch"] else 0
    use_mtp = bool(req.get("mtp", False)) and ctx <= 131072 and not use_host_kv
    batch = max(1024, pub) if use_mtp else (512 if ctx >= 131072 else 1024)
    ubatch = 512 if use_host_kv else (128 if ctx >= 131072 else 256)
    kv_host = (8192 if ctx >= 1048576 else 6144) if use_host_kv else 0
    load_mode = "mmap"
    split_parts = hw.compute_initial_split(gpus, topo["order"]) if len(topo["order"]) >= 2 else []

    if TUNED_PATH.exists():
        try:
            win = json.loads(TUNED_PATH.read_text(encoding="utf-8")).get(f"{model_id}:{ctx}", {}).get("config")
            if win:
                ncmoe = int(win.get("ncmoe", ncmoe))
                cache = int(win.get("cache", cache)) if req.get("moe_cache", True) else 0
                pub = int(win.get("pub", pub))
                kv_host = int(win.get("kv_host_mib", kv_host))
                load_mode = win.get("load_mode", load_mode)
                if win.get("split_parts"):
                    split_parts = win["split_parts"]
                if use_mtp and pub > batch:
                    batch = pub
        except Exception:
            pass

    vision_mode = req.get("vision_mode", "auto")
    mmproj_dev = ""
    if vision_mode != "off" and mmproj_path:
        mmproj_dev = "CUDA1" if (vision_mode == "auto" and use_host_kv and len(gpus) >= 2 and caps["mmproj_device"]) else "CPU"

    cuda_env = topos["multi_best_first"]["cuda_env"] if (mmproj_dev == "CUDA1" and "multi_best_first" in topos) else topo["cuda_env"]
    return {
        "engine": engine, "binary": binary, "caps": caps, "topology": topo_key,
        "cuda_visible_devices": cuda_env, "model_id": model_id, "model": model_path,
        "lora": lora_path, "mmproj": mmproj_path if vision_mode != "off" else "",
        "mmproj_dev": mmproj_dev, "image_max_tokens": int(req.get("image_max_tokens", 1024) or 0),
        "ctx": ctx, "kv": kv, "batch": batch, "ubatch": ubatch, "ncmoe": ncmoe,
        "cache_mib": cache, "pub": pub, "kv_host_mib": kv_host, "load_mode": load_mode,
        "mtp": use_mtp, "split_parts": split_parts, "idle_seconds": int(req.get("idle_seconds", 1800)),
        "cline_ctx": int((ctx * 0.78) // 2000 * 2000),
    }


def apply_plan_files(plan):
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    if INI_PATH.exists():
        shutil.copy2(INI_PATH, SNAPSHOT_DIR / f"models.bak-{ts}.ini")
    if SERVICE_PATH.exists():
        shutil.copy2(SERVICE_PATH, SNAPSHOT_DIR / f"router.bak-{ts}.service")

    env_line = f'Environment="CUDA_VISIBLE_DEVICES={plan["cuda_visible_devices"]}"\n' if plan["cuda_visible_devices"] else ""
    SERVICE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SERVICE_PATH.write_text(
        "[Unit]\nDescription=LLM Router (Managed by llama-moe-workbench)\nAfter=network-online.target\n\n"
        "[Service]\nType=simple\n"
        f"{env_line}"
        f"ExecStart={plan['binary']} --models-preset {INI_PATH} --models-max 1 --host {CFG['router_host']} --port {CFG['router_port']} --no-webui\n"
        "Nice=10\nRestart=always\nRestartSec=3\n\n"
        "[Install]\nWantedBy=default.target\n",
        encoding="utf-8",
    )

    INI_PATH.parent.mkdir(parents=True, exist_ok=True)
    sec = [
        "version = 1", "", "[*]",
        "n-gpu-layers = 999", "main-gpu = 0", "flash-attn = on", "parallel = 1",
        "jinja = true", f"sleep-idle-seconds = {plan['idle_seconds']}", "",
        f"[{plan['model_id']}]",
        f"model = {plan['model']}",
        f"ctx-size = {plan['ctx']}",
        f"cache-type-k = {plan['kv']}",
        f"cache-type-v = {plan['kv']}",
        f"batch-size = {plan['batch']}",
        f"ubatch-size = {plan['ubatch']}",
        "override-tensor = per_layer_token_embd=CPU",
    ]
    if plan["caps"]["load_mode"]:
        sec.extend([f"load-mode = {plan['load_mode']}", f"lazy-mode = {'on' if plan['load_mode'] == 'mmap' else 'off'}"])
    if plan["split_parts"]:
        sec.extend(["split-mode = layer", "tensor-split = " + ",".join(f"{x:.2f}" for x in plan["split_parts"])])
    elif plan["mmproj_dev"] == "CUDA1":
        sec.extend(["split-mode = layer", "tensor-split = 19.00,0.01"])
    else:
        sec.append("split-mode = none")
    if plan["lora"]: sec.append(f"lora = {plan['lora']}")
    if plan["ncmoe"] > 0: sec.append(f"n-cpu-moe = {plan['ncmoe']}")
    if plan["cache_mib"] > 0 and plan["caps"]["moe_cache"]:
        sec.extend([f"moe-cache-mib = {plan['cache_mib']}", "moe-cache-cpu-share = 0.00"])
    if plan["pub"] > 0 and plan["caps"]["prefill_ubatch"]:
        sec.extend(["prefill-min-tokens = 4096", f"prefill-ubatch = {plan['pub']}"])
    if plan["kv_host_mib"] > 0 and plan["caps"]["kv_host"]:
        sec.extend([f"kv-host-mib = {plan['kv_host_mib']}", "kv-hot-mib = 96", "cache-ram = 0"])
        if plan["caps"]["fit"]: sec.append("fit = off")
    if plan["mtp"]:
        sec.extend(["spec-type = draft-mtp", "spec-draft-n-max = 2"])
    if plan["mmproj"]:
        sec.append(f"mmproj = {plan['mmproj']}")
        if plan["mmproj_dev"] == "CUDA1":
            sec.extend(["mmproj-offload = true", "mmproj-device = CUDA1"])
        else:
            sec.append("no-mmproj-offload = true")
        if plan["image_max_tokens"] > 0 and plan["caps"]["image_max_tokens"]:
            sec.append(f"image-max-tokens = {plan['image_max_tokens']}")
    INI_PATH.write_text("\n".join(sec) + "\n", encoding="utf-8")


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>Universal LLM MoE Control Panel</title>
<style>
  :root{--bg:#0f1117;--card:#171a23;--c2:#1e2230;--b:#2a3042;--t:#e6e9f2;--m:#939db8;--a:#5b8cff;--g:#38c172;--r:#ef5350}
  *{box-sizing:border-box} body{margin:0;font-family:system-ui,sans-serif;background:var(--bg);color:var(--t);font-size:14px}
  header{display:flex;justify-content:space-between;align-items:center;padding:14px 20px;background:var(--card);border-bottom:1px solid var(--b)}
  .grid{display:grid;grid-template-columns:420px 1fr;gap:14px;padding:16px 20px} @media(max-width:960px){.grid{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--b);border-radius:10px;padding:14px;margin-bottom:12px}
  h2{margin:0 0 10px;font-size:12px;text-transform:uppercase;color:var(--m);letter-spacing:.7px}
  select,input{width:100%;padding:8px;border-radius:6px;border:1px solid var(--b);background:#0d1018;color:var(--t);margin-bottom:10px}
  .ctx-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-bottom:10px}
  button{cursor:pointer;padding:8px 12px;border-radius:6px;border:1px solid var(--b);background:var(--c2);color:var(--t);font-weight:600}
  button.active,button.primary{background:var(--a);border-color:var(--a);color:#fff}
  pre{background:#090b10;border:1px solid var(--b);border-radius:8px;padding:10px;font-size:12px;color:#b9d1ff;white-space:pre-wrap}
  .row{display:flex;justify-content:space-between;align-items:center;padding:6px 8px;background:var(--c2);border-radius:6px;margin-bottom:6px}
</style></head>
<body>
<header><strong>Universal LLM MoE Control Panel</strong><span id="hdr">Detecting hardware...</span></header>
<div class="grid">
  <div class="card">
    <h2>Model &amp; Context Tier</h2>
    <select id="model"></select>
    <div class="ctx-grid">
      <button class="ctx" data-c="32768">32K</button><button class="ctx" data-c="65536">64K</button>
      <button class="ctx active" data-c="131072">128K</button><button class="ctx" data-c="262144">256K</button>
      <button class="ctx" data-c="524288">512K</button><button class="ctx" data-c="1048576">1M</button>
    </div>
    <select id="engine"><option value="betelgeuse">Auto — Betelgeuse (bel-server)</option><option value="stock">Fallback — Stock llama-server</option></select>
    <select id="vision"><option value="auto">Vision: Auto (Idle Secondary GPU on 512K–1M, CPU on 32K–256K)</option><option value="cpu">Vision: Force CPU</option><option value="off">Vision: Off</option></select>
    <div class="row"><span>GPU MoE Cache</span><input type="checkbox" id="cache" checked style="width:auto;margin:0"/></div>
    <div class="row"><span>Speculative MTP (32K–128K)</span><input type="checkbox" id="mtp" checked style="width:auto;margin:0"/></div>
    <button class="primary" style="width:100%;padding:11px;margin-top:8px" onclick="apply()">⚡ Apply &amp; Restart Router</button>
  </div>
  <div>
    <div class="card"><h2>Detected Hardware</h2><pre id="hw">Loading...</pre></div>
    <div class="card"><h2>Automated Plan Preview</h2><pre id="plan">Loading...</pre></div>
  </div>
</div>
<script>
let ctx = 131072;
async function api(p, o){ return (await fetch(p, o)).json(); }
function req(){ return {model_id:document.getElementById('model').value, ctx, engine:document.getElementById('engine').value, vision_mode:document.getElementById('vision').value, moe_cache:document.getElementById('cache').checked, mtp:document.getElementById('mtp').checked}; }
async function refresh(){ const p = await api('/api/plan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(req())}); document.getElementById('plan').textContent = JSON.stringify(p, null, 2); }
async function apply(){ const r = await api('/api/apply',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(req())}); alert(r.ok ? 'Applied & restarted router!' : ('Error: ' + r.error)); }
async function init(){
  const s = await api('/api/status');
  document.getElementById('hdr').textContent = `Router: ${s.service} | GPUs: ${s.gpus.length}`;
  document.getElementById('hw').textContent = s.gpus.map(g => `GPU ${g.index}: ${g.name} | ${g.used_mib}/${g.total_mib} MiB (${g.free_mib} MiB free) | PCIe Gen${g.pcie_gen_max} x${g.pcie_width_cur}`).join('\n') || 'No NVIDIA GPUs detected';
  document.getElementById('model').innerHTML = Object.entries(s.models_cfg).map(([k,v]) => `<option value="${k}">${v.label || k}</option>`).join('');
  document.querySelectorAll('.ctx').forEach(b => b.onclick = () => { document.querySelectorAll('.ctx').forEach(x=>x.classList.remove('active')); b.classList.add('active'); ctx=Number(b.dataset.c); refresh(); });
  document.querySelectorAll('select,input').forEach(e => e.oninput = refresh);
  refresh();
}
init();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): return
    def _json(self, obj, code=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(raw)))
        self.end_headers(); self.wfile.write(raw)
    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/":
            raw = HTML.encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store"); self.send_header("Content-Length", str(len(raw)))
            self.end_headers(); self.wfile.write(raw)
        elif p == "/api/status":
            self._json({"service": service_status(), "gpus": hw.detect_gpus(), "models": router_models(), "models_cfg": CFG["models"]})
        else:
            self.send_error(404)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}
        p = urlparse(self.path).path
        if p == "/api/plan":
            self._json(resolve_plan(body))
        elif p == "/api/apply":
            try:
                plan = resolve_plan(body)
                apply_plan_files(plan)
                subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
                subprocess.run(["systemctl", "--user", "restart", SERVICE_NAME], check=False)
                self._json({"ok": True, "plan": plan})
            except Exception as ex:
                self._json({"ok": False, "error": str(ex)})
        else:
            self.send_error(404)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    srv = ThreadingHTTPServer(("127.0.0.1", UI_PORT), Handler)
    print(f"Universal LLM MoE Control Panel: http://127.0.0.1:{UI_PORT}")
    srv.serve_forever()
