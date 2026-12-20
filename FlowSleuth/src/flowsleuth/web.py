"""Dependency-free local review cockpit for FlowSleuth."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path, PurePosixPath
import tempfile
from urllib.parse import urlparse

from .agent import diagnose
from .evidence import MAX_FILE_BYTES, MAX_FILES, extract_evidence


MAX_REQUEST_BYTES = 512 * 1024


APP_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>FlowSleuth - CFD Run Diagnostics</title>
  <style>
    :root{--ink:#111a22;--muted:#65717c;--paper:#f4f2ec;--panel:#fff;--line:#d8d5cc;--orange:#e66a3a;--teal:#1e7674;--navy:#142b3b}
    *{box-sizing:border-box} body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
    .shell{display:grid;grid-template-columns:300px 1fr;min-height:100vh;background:linear-gradient(90deg,var(--navy) 0 300px,var(--paper) 300px)}.side{background:var(--navy);color:#eef5f6;padding:34px 28px;position:sticky;top:0;height:100vh}
    .brand{font-size:26px;font-weight:750;letter-spacing:-.6px}.brand b{color:#75d0c7}.kicker{margin-top:6px;color:#afc2cb;font-size:12px;letter-spacing:1.7px;text-transform:uppercase}
    .side label{display:block;margin:34px 0 8px;color:#bcd0d7;font-size:12px;text-transform:uppercase;letter-spacing:1.2px}.side select,.side input[type=file]{width:100%;border:1px solid #4a6572;background:#203b4b;color:white;padding:12px;border-radius:8px}.side input[type=file]{font-size:12px;padding:9px}.side input::file-selector-button{border:0;border-radius:5px;padding:6px 8px;margin-right:8px;background:#dce9e9;color:#173445;font-weight:650}
    button{width:100%;margin-top:14px;padding:13px;border:0;border-radius:8px;background:var(--orange);color:white;font-weight:700;cursor:pointer}button:disabled{opacity:.55;cursor:wait}
    .safe{margin-top:30px;padding-top:22px;border-top:1px solid #385362;color:#bdd0d6;font-size:13px}.safe strong{color:#fff;display:block;margin-bottom:5px}
    main{padding:44px clamp(28px,5vw,80px)}.hero{display:flex;align-items:flex-end;justify-content:space-between;gap:30px}.hero h1{font-size:clamp(34px,5vw,64px);line-height:1;margin:0;letter-spacing:-2px;max-width:760px}.hero p{max-width:520px;color:var(--muted);margin:18px 0 0}
    .metrics{display:grid;grid-template-columns:repeat(3,minmax(160px,1fr));gap:14px;margin:36px 0}.metric,.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;box-shadow:0 8px 24px #142b3b0b}.metric{padding:20px}.metric span{display:block;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:1px}.metric strong{font-size:32px;letter-spacing:-1px}.metric.improvement strong{color:var(--teal)}
    .workspace{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(280px,.8fr);gap:18px}.card{padding:24px}.card h2{margin:0 0 14px;font-size:14px;text-transform:uppercase;letter-spacing:1.2px;color:var(--muted)}
    .finding{font-size:28px;line-height:1.15;letter-spacing:-.5px;margin:6px 0 10px}.confidence{display:inline-flex;background:#e5f2ef;color:#125b58;border-radius:999px;padding:6px 10px;font-weight:700;font-size:13px}.summary{color:#4e5962;max-width:760px}
    .evidence{list-style:none;padding:0;margin:18px 0 0}.evidence li{padding:13px 0;border-top:1px solid #ebe8e0}.evidence code{display:block;color:var(--teal);font-weight:700;margin-bottom:3px}.actions{counter-reset:item;list-style:none;padding:0}.actions li{counter-increment:item;margin:11px 0;padding-left:35px;position:relative}.actions li:before{content:counter(item);position:absolute;left:0;top:-1px;width:24px;height:24px;border-radius:50%;background:var(--orange);color:#fff;text-align:center;font-size:12px;line-height:24px;font-weight:700}
    .tags{display:flex;flex-wrap:wrap;gap:7px}.tag{background:#eceae4;border:1px solid #d7d2c8;border-radius:999px;padding:5px 9px;font:12px ui-monospace,SFMono-Regular,Menlo,monospace}.approval{margin-top:18px;border-left:4px solid var(--orange);padding:11px 14px;background:#fff4ed;color:#6b3320}
    .trajectory{margin-top:18px}.event{display:grid;grid-template-columns:28px 1fr;gap:10px;padding:10px 0;border-top:1px solid #ebe8e0}.event i{display:grid;place-items:center;width:24px;height:24px;border-radius:50%;background:var(--navy);color:#fff;font-style:normal;font-size:11px}.event b{display:block;font-size:13px}.event small{color:var(--muted)}
    .empty{color:var(--muted);padding:40px 0}.status{min-height:24px;color:#cde0e6;margin-top:10px;font-size:13px}.footer{margin-top:34px;color:#7b848b;font-size:12px}
    @media(max-width:900px){.shell{grid-template-columns:1fr;background:var(--paper)}.side{position:static;height:auto}.workspace{grid-template-columns:1fr}.metrics{grid-template-columns:1fr}.hero{display:block}}
  </style>
</head>
<body>
<div class="shell">
  <aside class="side">
    <div class="brand">Flow<b>Sleuth</b></div>
    <div class="kicker">Evidence-bound CFD diagnostics</div>
    <label for="case-select">Benchmark case</label>
    <select id="case-select"></select>
    <label for="case-files">Or choose a local case folder</label>
    <input id="case-files" type="file" webkitdirectory multiple>
    <button id="run">Run diagnostic</button>
    <div class="status" id="status"></div>
    <div class="safe"><strong>Read-only by design</strong>No case files are changed and no solver is rerun. Remediation always requires qualified human approval.</div>
  </aside>
  <main>
    <section class="hero">
      <div><h1>Find the cause,<br>not just the crash.</h1><p>FlowSleuth separates initiating CFD faults from downstream symptoms, binds every claim to file-and-line evidence, and produces a bounded action plan.</p></div>
    </section>
    <section class="metrics">
      <div class="metric"><span>Keyword baseline</span><strong id="baseline">--</strong></div>
      <div class="metric"><span>Verified agent</span><strong id="agent-score">--</strong></div>
      <div class="metric improvement"><span>Measured improvement</span><strong id="delta">--</strong></div>
    </section>
    <section class="workspace">
      <div class="card" id="diagnosis"><h2>Diagnostic report</h2><div class="empty">Choose a case and run the evidence-bound workflow.</div></div>
      <div class="card"><h2>Agent trajectory</h2><div id="trajectory" class="trajectory"><div class="empty">The tool calls and checkpoints will appear here.</div></div></div>
    </section>
    <div class="footer">Synthetic benchmark data only. Exact results are generated locally with Python standard-library dependencies.</div>
  </main>
</div>
<script>
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const select=document.querySelector('#case-select'),files=document.querySelector('#case-files'),run=document.querySelector('#run'),status=document.querySelector('#status');
async function boot(){
  const [cases,metrics]=await Promise.all([fetch('/api/cases').then(r=>r.json()),fetch('/api/metrics').then(r=>r.json())]);
  select.innerHTML=cases.map(c=>`<option value="${esc(c.case_id)}">${esc(c.case_id)} - ${esc(c.title)}</option>`).join('');
  const b=metrics.baseline,a=metrics.agent;document.querySelector('#baseline').textContent=b.toFixed(2);document.querySelector('#agent-score').textContent=a.toFixed(2);document.querySelector('#delta').textContent=`+${(a-b).toFixed(2)}`;
  select.value='case-12-cascade';
}
function show(result){
  const p=result.prediction,e=result.evidence;
  const evidence=e.length?e.map(x=>`<li><code>${esc(x.evidence_id)}</code>${esc(x.text)}</li>`).join(''):'<li>No causal evidence met the diagnostic threshold.</li>';
  document.querySelector('#diagnosis').innerHTML=`<h2>Diagnostic report</h2><div class="finding">${esc(p.title)}</div><span class="confidence">${Math.round(p.confidence*100)}% diagnostic confidence</span><p class="summary">${esc(p.summary)}</p><h2>Evidence</h2><ul class="evidence">${evidence}</ul><h2>Bounded actions</h2><ol class="actions">${p.recommended_actions.map(x=>`<li><code>${esc(x)}</code></li>`).join('')}</ol><h2>Alternatives considered</h2><div class="tags">${(p.alternatives_considered||[]).map(x=>`<span class="tag">${esc(x)}</span>`).join('')||'None with material support'}</div><div class="approval"><strong>Human approval required.</strong> Review the evidence before changing or rerunning the case.</div>`;
  document.querySelector('#trajectory').innerHTML=result.trajectory.map(x=>`<div class="event"><i>${x.sequence}</i><div><b>${esc(x.stage)}</b><small>${esc(x.note)}</small></div></div>`).join('');
}
files.addEventListener('change',()=>{status.textContent=files.files.length?`${files.files.length} local files selected. They remain read-only.`:''});
async function requestBody(){
  if(!files.files.length)return {case_id:select.value};
  const selected=[...files.files].filter(file=>file.name.toLowerCase()!=='case.json');
  if(selected.length>40)throw new Error('Choose a folder with at most 40 files.');
  const total=selected.reduce((sum,file)=>sum+file.size,0);if(total>450000)throw new Error('Selected text files exceed the 450 KB demo limit.');
  const uploaded=await Promise.all(selected.map(async file=>{const parts=(file.webkitRelativePath||file.name).split('/');if(parts.length>1)parts.shift();return {path:parts.join('/'),content:await file.text()}}));
  return {files:uploaded};
}
run.addEventListener('click',async()=>{run.disabled=true;status.textContent='Extracting evidence and testing hypotheses…';try{const response=await fetch('/api/diagnose',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(await requestBody())});const body=await response.json();if(!response.ok)throw new Error(body.error||'Request failed');show(body);status.textContent=body.input_source==='upload'?'Verified uploaded copy. Original files unchanged.':'Verified. No case files changed.'}catch(error){status.textContent=error.message}finally{run.disabled=false}});
boot().catch(error=>status.textContent=error.message);
</script>
</body></html>"""


def _read_metrics(results_dir: Path) -> dict[str, float]:
    baseline = json.loads((results_dir / "baseline.json").read_text(encoding="utf-8"))
    agent = json.loads((results_dir / "agent-v2.json").read_text(encoding="utf-8"))
    return {"baseline": float(baseline["mean_score"]), "agent": float(agent["mean_score"])}


def _case_path(benchmark: Path, case_id: str) -> Path:
    if not case_id or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789-" for character in case_id):
        raise ValueError("invalid case id")
    candidate = benchmark / "cases" / case_id
    if not candidate.is_dir() or not (candidate / "case.json").is_file():
        raise ValueError("unknown case id")
    return candidate


def _trajectory_note(event: dict[str, object]) -> str:
    stage = str(event["stage"])
    if stage == "tool:evidence_extraction":
        return f"Captured {event['evidence_count']} immutable file/line signals."
    if stage == "agent:hypothesis_ranking":
        ranking = event.get("ranking", [])
        return f"Compared {len(ranking)} supported causal hypotheses."
    if stage == "agent:candidate":
        prediction = event.get("prediction", {})
        if isinstance(prediction, dict) and prediction.get("root_cause") == "insufficient_evidence":
            return "Abstained because no hypothesis cleared the safety threshold."
        return "Selected the best initiating cause and separated downstream symptoms."
    if stage.startswith("tool:verification"):
        return "Accepted citations, action bounds, confidence, and the human checkpoint." if event.get("accepted") else "Returned deterministic feedback for one retry."
    if stage == "agent:final":
        return "Released a verified, user-facing diagnosis."
    return "Recorded workflow state."


def _materialize_uploaded_case(directory: Path, files: object) -> Path:
    if not isinstance(files, list) or not files:
        raise ValueError("at least one uploaded text file is required")
    if len(files) > min(40, MAX_FILES):
        raise ValueError("uploaded case exceeds the 40-file demo limit")

    case_dir = directory / "uploaded-case"
    case_dir.mkdir()
    seen: set[str] = set()
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("each uploaded file must include a path and text content")
        raw_path = item.get("path")
        content = item.get("content")
        if not isinstance(raw_path, str) or not isinstance(content, str):
            raise ValueError("each uploaded file must include a path and text content")
        if "\\" in raw_path or "\0" in raw_path or any(ord(character) < 32 for character in raw_path):
            raise ValueError("uploaded paths must use forward slashes")
        relative = PurePosixPath(raw_path)
        if (
            not raw_path
            or relative.is_absolute()
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise ValueError(f"unsafe uploaded path: {raw_path!r}")
        if relative.name.casefold() == "case.json":
            continue
        normalized = relative.as_posix()
        seen_key = normalized.casefold()
        if seen_key in seen:
            raise ValueError(f"duplicate uploaded path: {normalized}")
        seen.add(seen_key)
        try:
            encoded = content.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError(f"uploaded file is not valid Unicode text: {normalized}") from error
        if len(encoded) > MAX_FILE_BYTES:
            raise ValueError(f"uploaded file exceeds the {MAX_FILE_BYTES}-byte safety limit: {normalized}")
        target = case_dir.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    (case_dir / "case.json").write_text(
        json.dumps({"case_id": "uploaded-case", "title": "User-provided read-only case copy"}),
        encoding="utf-8",
    )
    return case_dir


def _diagnosis_response(case_dir: Path, input_source: str) -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="flowsleuth-trajectory-") as directory:
        trajectory_path = Path(directory) / "trajectory.jsonl"
        prediction = diagnose(case_dir, trajectory_path=trajectory_path)
        events = [json.loads(line) for line in trajectory_path.read_text(encoding="utf-8").splitlines()]
    evidence_by_id = {item.evidence_id: item.to_dict() for item in extract_evidence(case_dir)}
    cited = [evidence_by_id[evidence_id] for evidence_id in prediction["evidence_ids"]]
    trajectory = [
        {"sequence": event["sequence"], "stage": event["stage"], "note": _trajectory_note(event)}
        for event in events
    ]
    return {
        "prediction": prediction,
        "evidence": cited,
        "trajectory": trajectory,
        "input_source": input_source,
    }


def create_handler(benchmark: Path, results_dir: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _json(self, body: object, status: HTTPStatus = HTTPStatus.OK) -> None:
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802 - stdlib interface
            path = urlparse(self.path).path
            if path == "/":
                payload = APP_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if path == "/api/cases":
                cases = []
                for metadata_path in sorted((benchmark / "cases").glob("*/case.json")):
                    cases.append(json.loads(metadata_path.read_text(encoding="utf-8")))
                self._json(cases)
                return
            if path == "/api/metrics":
                self._json(_read_metrics(results_dir))
                return
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802 - stdlib interface
            if urlparse(self.path).path != "/api/diagnose":
                self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_REQUEST_BYTES:
                    raise ValueError("invalid request size")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError("request body must be a JSON object")
                if "files" in request:
                    with tempfile.TemporaryDirectory(prefix="flowsleuth-upload-") as directory:
                        case_dir = _materialize_uploaded_case(Path(directory), request["files"])
                        response = _diagnosis_response(case_dir, "upload")
                else:
                    case_dir = _case_path(benchmark, str(request.get("case_id", "")))
                    response = _diagnosis_response(case_dir, "benchmark")
                self._json(response)
            except (ValueError, json.JSONDecodeError, KeyError) as error:
                self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


def serve(benchmark: Path, results_dir: Path, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), create_handler(benchmark, results_dir))
    print(f"FlowSleuth cockpit: http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
