
from slm_quantbench.human_eval import export_for_human_eval
import os, json, tempfile
def test_export(tmp_path):
    sessions = [
        {"session_id":"s1","scenario_id":"sc","turns":[{"turn_index":0,"role":"user","content":"Hello"}]},
        {"session_id":"s2","scenario_id":"sc2","turns":[{"turn_index":0,"role":"user","content":"Hi"}]}
    ]
    out = str(tmp_path)
    html = export_for_human_eval(sessions, out)
    assert os.path.exists(os.path.join(out, "sessions.jsonl"))
    assert os.path.exists(html)
