
from __future__ import annotations
import os
import json
from typing import Dict, Any, List, Optional
import datetime
import html

def _load_manifest(exp_dir: str) -> Dict[str, Any]:
    path = os.path.join(exp_dir, 'manifest.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f"manifest.json not found in {exp_dir}")
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def _gather_metrics(exp_dir: str) -> Dict[str, Any]:
    metrics_dir = os.path.join(exp_dir, 'metrics')
    out = {}
    if not os.path.isdir(metrics_dir):
        return out
    for fn in sorted(os.listdir(metrics_dir)):
        if fn.endswith('.json'):
            with open(os.path.join(metrics_dir, fn), 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                except Exception:
                    continue
            out[fn] = data
    return out

def _gather_sessions(exp_dir: str) -> Dict[str, Any]:
    sessions_dir = os.path.join(exp_dir, 'sessions')
    out = {}
    if not os.path.isdir(sessions_dir):
        return out
    for fn in sorted(os.listdir(sessions_dir)):
        if fn.endswith('.json'):
            with open(os.path.join(sessions_dir, fn), 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                except Exception:
                    continue
            out[fn] = data
    return out

def generate_html_report(exp_dir: str, out_path: str) -> str:
    manifest = _load_manifest(exp_dir)
    metrics = _gather_metrics(exp_dir)
    sessions = _gather_sessions(exp_dir)
    now = datetime.datetime.utcnow().isoformat() + 'Z'
    title = f"SLM-QuantBench Report - {manifest.get('experiment_id', 'unknown')}"
    rows = []
    # summarize runs from manifest
    runs = manifest.get('runs', [])
    for r in runs:
        rows.append(r)
    # build HTML
    html_lines = []
    html_lines.append("<!doctype html><html><head><meta charset='utf-8'><title>{}</title>".format(html.escape(title)))
    html_lines.append("<style>body{font-family:Arial;} table{border-collapse:collapse;width:100%;} th,td{border:1px solid #ddd;padding:6px;} th{background:#f2f2f2;} .metric{background:#fafafa;padding:8px;margin:6px 0;}</style></head><body>")
    html_lines.append(f"<h1>{html.escape(title)}</h1>")
    html_lines.append(f"<div>Generated at: {html.escape(now)}</div>")
    # manifest summary
    html_lines.append("<h2>Manifest summary</h2>")
    html_lines.append("<pre>{}</pre>".format(html.escape(json.dumps(manifest.get('config', {}), indent=2))))

    # runs table
    html_lines.append("<h2>Runs</h2>")
    if rows:
        html_lines.append("<table><thead><tr><th>#</th><th>model</th><th>agent</th><th>scenario</th><th>rep</th><th>session</th></tr></thead><tbody>")
        for i, r in enumerate(rows):
            session_link = r.get('session_file', '')
            html_lines.append("<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(i+1, html.escape(str(r.get('model'))), html.escape(str(r.get('agent'))), html.escape(str(r.get('scenario'))), html.escape(str(r.get('rep'))), html.escape(session_link)))
        html_lines.append("</tbody></table>")
    else:
        html_lines.append("<div>No runs recorded in manifest.</div>")

    # metrics summary
    html_lines.append("<h2>Metrics</h2>")
    if metrics:
        html_lines.append("<div class='metric'><table><thead><tr><th>file</th><th>metric name</th><th>value</th></tr></thead><tbody>")
        for fn, data in metrics.items():
            name = data.get('name', fn)
            val = data.get('value', str(data))
            html_lines.append(f"<tr><td>{html.escape(fn)}</td><td>{html.escape(str(name))}</td><td>{html.escape(str(val))}</td></tr>")
        html_lines.append("</tbody></table></div>")
    else:
        html_lines.append("<div>No metric files found.</div>")

    # sessions list
    html_lines.append("<h2>Sessions</h2>")
    if sessions:
        for fn, s in sessions.items():
            html_lines.append(f"<h3>{html.escape(fn)}</h3>")
            # show short preview
            try:
                preview = json.dumps(s, indent=2)[:2000]
            except Exception:
                preview = str(s)
            html_lines.append(f"<pre>{html.escape(preview)}</pre>")
    else:
        html_lines.append("<div>No sessions found.</div>")

    html_lines.append("</body></html>")
    # write out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(html_lines))
    return out_path

def generate_notebook_template(exp_dir: str, out_path: str) -> str:
    # create a minimal Jupyter notebook (json) that loads manifest and metrics for further analysis
    manifest = _load_manifest(exp_dir)
    nb = {
        "cells": [
            {"cell_type":"markdown","metadata":{},"source":[f"# SLM-QuantBench Analysis Notebook - {manifest.get('experiment_id','')}\n"]},
            {"cell_type":"code","metadata":{},"source":["import json, os\nexp_dir = '"+exp_dir.replace("\\\\","/")+"' \nwith open(os.path.join(exp_dir,'manifest.json')) as f:\n    manifest = json.load(f)\nmanifest\n"], "outputs": [], "execution_count": None}
        ],
        "metadata": {"kernelspec": {"name":"python3","language":"python","display_name":"Python 3"}},
        "nbformat": 4,
        "nbformat_minor": 2
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=2)
    return out_path
