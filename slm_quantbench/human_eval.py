
from __future__ import annotations
from typing import List, Dict, Any
import json, os, datetime

def export_for_human_eval(sessions: List[Dict[str, Any]], out_dir: str, annotator_html_name: str = "annotator.html") -> str:
    """
    Export sessions (list of AgentSession dicts) to out_dir as sessions.jsonl and produce a static HTML annotator
    that allows human raters to review and export annotations.

    Returns path to the annotator HTML.
    """
    os.makedirs(out_dir, exist_ok=True)
    jsonl_path = os.path.join(out_dir, "sessions.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for s in sessions:
            f.write(json.dumps(s, ensure_ascii=False) + "\\n")

    # create a simple annotator HTML that fetches sessions.jsonl and allows rating
    html = r\"\"\"<!doctype html>
<html>
<head><meta charset="utf-8"><title>SLM-QuantBench Annotator</title>
<style>
body { font-family: Arial, sans-serif; margin: 20px; }
.session { border: 1px solid #ddd; padding: 12px; margin-bottom: 12px; }
.controls { margin-top: 8px; }
textarea { width: 100%; height: 80px; }
button { padding: 8px 12px; margin-right: 8px; }
</style>
</head>
<body>
<h2>SLM-QuantBench Human Annotator</h2>
<p>Use the controls to rate each session. After annotating, click "Download Annotations" to save a JSONL file.</p>
<div id="container"></div>
<button id="download">Download Annotations</button>
<script>
async function loadSessions() {
  const resp = await fetch('sessions.jsonl');
  const text = await resp.text();
  const lines = text.trim().split('\\n').filter(Boolean);
  const sessions = lines.map(l => JSON.parse(l));
  return sessions;
}

function renderSession(s, idx) {
  const div = document.createElement('div');
  div.className = 'session';
  const header = document.createElement('div');
  header.innerHTML = `<strong>Session ${idx} - ${s.session_id} - ${s.scenario_id || ''}</strong>`;
  div.appendChild(header);
  const pre = document.createElement('pre');
  pre.textContent = JSON.stringify(s, null, 2);
  div.appendChild(pre);
  const controls = document.createElement('div');
  controls.className = 'controls';
  controls.innerHTML = `
    <label>Helpfulness (1-5): <input type="number" min="1" max="5" value="3" id="help_${idx}"></label>
    <label>Accuracy (1-5): <input type="number" min="1" max="5" value="3" id="acc_${idx}"></label>
    <label>Hallucination? <select id="hall_${idx}"><option value="no">No</option><option value="yes">Yes</option></select></label>
    <div>Notes:<br><textarea id="note_${idx}"></textarea></div>
  `;
  div.appendChild(controls);
  return div;
}

(async ()=>{
  const sessions = await loadSessions();
  const container = document.getElementById('container');
  sessions.forEach((s,i)=>{
    const el = renderSession(s, i);
    container.appendChild(el);
  });
  document.getElementById('download').onclick = () => {
    const annotations = sessions.map((s,i)=>({
      session_id: s.session_id,
      scenario_id: s.scenario_id || null,
      helpfulness: document.getElementById('help_' + i).value,
      accuracy: document.getElementById('acc_' + i).value,
      hallucination: document.getElementById('hall_' + i).value,
      notes: document.getElementById('note_' + i).value
    }));
    const blob = new Blob([annotations.map(a=>JSON.stringify(a)).join('\\n')], {type: 'application/json'});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'annotations.jsonl';
    a.click();
    URL.revokeObjectURL(url);
  };
})();
</script>
</body>
</html>\"\"\"

    html_path = os.path.join(out_dir, annotator_html_name)
    with open(html_path, 'w', encoding='utf-8') as hf:
        hf.write(html)
    return html_path
