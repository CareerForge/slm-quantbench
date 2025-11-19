
from slm_quantbench.logits import softmax, kl_divergence, topk_from_logits, compare_logits_topk, save_topk_logits, load_topk_logits
import os, tempfile

def test_softmax_and_kl():
    a = [2.0, 1.0, 0.1]
    b = [1.5, 1.2, 0.2]
    pa = softmax(a)
    pb = softmax(b)
    assert abs(sum(pa) - 1.0) < 1e-6
    kl = kl_divergence(pa, pb)
    assert kl >= 0.0

def test_topk_and_compare():
    logits1 = [0.1 * i for i in range(100)]
    logits2 = [0.1 * (i + (1 if i%10==0 else 0)) for i in range(100)]
    res = compare_logits_topk(logits1, logits2, k=5)
    assert 'kl' in res and 'topk_overlap' in res

def test_save_and_load_topk(tmp_path):
    token_ids = [1,2,3]
    topk = [(1, 0.5), (2, 0.4)]
    p = os.path.join(tmp_path, 'topk.json.gz')
    save_topk_logits(p, token_ids, topk)
    obj = load_topk_logits(p)
    assert obj['token_ids'] == token_ids
    assert len(obj['topk']) == 2
