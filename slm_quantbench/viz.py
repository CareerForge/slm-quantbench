
from __future__ import annotations
from typing import Any
import difflib
import html
import os

def _turn_to_str(turn) -> str:
    parts = []
    parts.append(f"[{turn.turn_index}] {turn.role.upper()}: {turn.content}")
    if turn.tool_call:
        tc = turn.tool_call
        parts.append(f" TOOL_CALL: {tc.get('name')} ARGS: {tc.get('args')} RETURN: {tc.get('return_value')}")
    return "\\n".join(parts)

def render_session_diff(session_a, session_b, out_path: str) -> str:
    \"\"\"Render a simple HTML side-by-side diff between two AgentSession objects.
    Returns path to generated HTML file.
    \"\"\"
    # produce text representations per turn
    a_lines = [_turn_to_str(t) for t in session_a.turns]
    b_lines = [_turn_to_str(t) for t in session_b.turns]
    # create unified diff
    diff = difflib.unified_diff(a_lines, b_lines, fromfile='baseline', tofile='variant', lineterm='')
    diff_html_lines = []
    for line in diff:
        esc = html.escape(line)
        # color coding for diff markers
        if line.startswith('---') or line.startswith('+++') or line.startswith('@@'):
            diff_html_lines.append(f'<div class="meta">{esc}</div>')
        elif line.startswith('-'):
            diff_html_lines.append(f'<div class="removed">{esc}</div>')
        elif line.startswith('+'):
            diff_html_lines.append(f'<div class="added">{esc}</div>')
        else:
            diff_html_lines.append(f'<div class="context">{esc}</div>')

    html_page = f"""<!doctype html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <title>Session Diff</title>
      <style>
        body {{ font-family: monospace; white-space: pre; }}
        .removed {{ background-color: #ffecec; }}
        .added {{ background-color: #eaffea; }}
        .context {{ background-color: #f7f7f7; }}
        .meta {{ color: #666; font-style: italic; }}
        .container {{ padding: 10px; }}
        .header {{ font-weight: bold; margin-bottom: 8px; }}
      </style>
    </head>
    <body>
      <div class="container">
        <div class="header">Session Diff - baseline vs variant</div>
        {''.join(diff_html_lines)}
      </div>
    </body>
    </html>
    """
    # ensure directory exists
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html_page)
    return out_path
