
import os, json, tempfile
from slm_quantbench.report import generate_html_report, generate_notebook_template

def test_generate_report(tmp_path):
    # create fake experiment dir
    exp_dir = os.path.join(tmp_path, 'exp1')
    os.makedirs(os.path.join(exp_dir, 'sessions'), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, 'metrics'), exist_ok=True)
    manifest = {'experiment_id':'exp_test', 'config':{'a':1}, 'runs':[{'model':'m','agent':'a','scenario':'s','rep':0,'session_file':'sessions/s1.json'}]}
    with open(os.path.join(exp_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f)
    # create a metric file and session
    with open(os.path.join(exp_dir, 'metrics', 's1__planning_depth.json'), 'w') as f:
        json.dump({'name':'planning_depth','value':2.0}, f)
    with open(os.path.join(exp_dir, 'sessions', 's1.json'), 'w') as f:
        json.dump({'session_id':'s1','scenario_id':'s','turns':[]}, f)
    out_html = os.path.join(tmp_path, 'report.html')
    path = generate_html_report(exp_dir, out_html)
    assert os.path.exists(path)
    # notebook template
    nbp = os.path.join(tmp_path, 'analysis.ipynb')
    nbpath = generate_notebook_template(exp_dir, nbp)
    assert os.path.exists(nbpath)
