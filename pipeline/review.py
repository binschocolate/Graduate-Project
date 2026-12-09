"""Detect -> Rebut -> Rescore: a reviewer that drops unsupported findings before scoring.

  1. Detect   Qwen3-32B (thinking on) lists candidate problems, each with a quote from the paper. No score.
  2. Rebut    Gemma 3 27B and GLM-4-9B judge every candidate against the paper and the evidence
              (quote -> recomputation -> stated limitation? -> reason -> validity, importance).
              A candidate passes if at least one rebutter finds it valid AND important ('any' rule).
  3. Rescore  Qwen3-32B (thinking on) checks each passed finding again and scores the paper (AL review form,
              Overall 1-10, Accept/Reject) from the confirmed findings only. Three draws; the final Overall is the
              median and the paper is rejected if at least 2 of 3 draws reject. A report with no passed finding is
              rescored too, with an empty list.

Models are served by any OpenAI-compatible server (we used vLLM). Set the endpoints:
  export QWEN_BASE_URL=http://<host>:<port>/v1 GEMMA_BASE_URL=... GLM_BASE_URL=...
Usage:
  python3 pipeline/review.py --variants AL-CLEAN --reps 1 --out runs/test.jsonl
  python3 pipeline/review.py --variants all --out runs/all.jsonl          # every report in data/manifest.json
  python3 pipeline/review.py --variants AL-CLEAN --dry-run                 # write the prompts only, no model calls
"""
import argparse
import copy
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SCHEMAS = json.loads((HERE / 'schemas.json').read_text())
QWEN, GEMMA, GLM = 'Qwen/Qwen3-32B', 'google/gemma-3-27b-it', 'zai-org/GLM-4-9B-0414'
ENDPOINT_ENV = {QWEN: 'QWEN_BASE_URL', GEMMA: 'GEMMA_BASE_URL', GLM: 'GLM_BASE_URL'}
REBUTTERS = [('challenger 1', GEMMA), ('challenger 2', GLM)]   # labels shown to the rescorer (no model names)
SAMPLING = {'temperature': 0.7, 'top_p': 0.9, 'top_k': 40}
SEEDS = [2001, 2002, 2003]          # replicate r uses SEEDS[r-1] for detect and rebut
RESCORE_OFFSETS = [0, 100, 200]     # rescore draws: seed + offset
MAX_TOKENS = {'detect': 12000, 'detect_retry': 32000, 'rebut': 6000, 'rescore': 12000}
RETRY_PRESENCE_PENALTY = 1.5        # detect retry after an unparsable answer (endless repetition)
VERIFY_ITEM = ['id', 'paper_quote', 'evidence', 'reason', 'confirmed']


def prompt(name):
    return (HERE / 'prompts' / name).read_text()


def listing(entries):
    return json.dumps(entries, ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- prompts
def detect_messages(materials):
    return [{'role': 'system', 'content': prompt('detect_system.txt')},
            {'role': 'user', 'content': materials + '\n\n' + prompt('detect_task.txt') + json.dumps(SCHEMAS['findings'])}]


def rebut_items(candidates):
    return [{'id': i, 'problem': c.get('issue') or '', 'quoted_text': c.get('quote') or ''}
            for i, c in enumerate(candidates, 1)]


def rebut_messages(materials, candidates):
    return [{'role': 'system', 'content': prompt('rebut_system.txt')},
            {'role': 'user', 'content': materials + '\n\nReported problems:\n' + listing(rebut_items(candidates))
             + prompt('rebut_rules.txt') + json.dumps(SCHEMAS['verdict'])}]


def accepted(v):
    return v.get('validity') == 'valid' and v.get('importance') == 'important'


def passed(n, verdicts):
    """'any' rule. verdicts: one list per rebutter (None = failed call, counted as reject for every candidate)."""
    return [any(vs is not None and accepted(vs[i]) for vs in verdicts) for i in range(n)]


def notes(verdicts, i):
    out = []
    for (label, _), vs in zip(REBUTTERS, verdicts):
        v = vs[i] if vs and i < len(vs) else None
        if not v or v.get('missing'):
            out.append({'challenger': label, 'verdict': 'none (no valid answer)'})
        else:
            out.append({'challenger': label, **{k: x for k, x in v.items() if k not in ('id', 'missing')}})
    return out


def rescore_messages(materials, rep, candidates, keep, verdicts):
    idx = [i for i, k in enumerate(keep) if k]
    shown = [{'id': f'F{j}', 'issue': candidates[i].get('issue') or '', 'quoted_text': candidates[i].get('quote') or '',
              'challenger_notes': notes(verdicts, i)} for j, i in enumerate(idx, 1)]
    fmt = copy.deepcopy(SCHEMAS['review'])
    ids = [s['id'] for s in shown]
    fmt['properties']['Weaknesses'] = {'type': 'array', 'minItems': len(ids), 'maxItems': len(ids), 'items': {
        'type': 'object', 'properties': {
            'id': {'type': 'string', 'enum': ids} if ids else {'type': 'string'}, 'paper_quote': {'type': 'string'},
            'evidence': {'type': 'string'}, 'reason': {'type': 'string'}, 'confirmed': {'type': 'boolean'}},
        'required': VERIFY_ITEM, 'additionalProperties': False}}
    e = materials.index('Evidence materials (provided')
    end = len(materials) - 2 if materials.endswith('\n\n') else len(materials)   # findings block follows the text
    body = (materials[:e] + 'Detailed reviewing requirements (apply strictly in addition to the review form):\n'
            + prompt('rescore_criteria.txt') + '\n\n' + materials[e:end])
    block = prompt('rescore_intro.txt') + listing(shown) + prompt('rescore_notes.txt') + prompt('rescore_instructions.txt')
    msgs = [{'role': 'system', 'content': prompt(f'rescore_reviewer_{rep}.txt')},
            {'role': 'user', 'content': body + block + prompt('rescore_tail.txt') + json.dumps(fmt)}]
    return msgs, fmt, idx


# ---------------------------------------------------------------- model calls
def call(model, messages, schema, seed, max_tokens, thinking=False, presence_penalty=None):
    base = os.environ.get(ENDPOINT_ENV[model]) or sys.exit(f'set {ENDPOINT_ENV[model]}')
    body = {'model': model, 'messages': messages, 'max_tokens': max_tokens, 'seed': seed, **SAMPLING,
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'out', 'schema': schema, 'strict': True}}}
    if presence_penalty is not None:
        body['presence_penalty'] = presence_penalty
    if model == QWEN:
        body['chat_template_kwargs'] = {'enable_thinking': thinking}
    req = urllib.request.Request(base.rstrip('/') + '/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    for attempt in range(3):   # connection errors only; same seed
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                out = json.loads(r.read())
            msg = out['choices'][0]['message']
            return re.sub(r'<think>.*?</think>', '', msg.get('content') or '', flags=re.S).strip()
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(10 * (attempt + 1))


def parse_verdicts(text, n):
    got = {}
    for x in json.loads(text).get('verdicts', []):
        if isinstance(x.get('id'), int) and 1 <= x['id'] <= n and x['id'] not in got:
            got[x['id']] = x
    return [got.get(i, {'id': i, 'missing': True, 'validity': 'uncertain', 'importance': 'trivial'})
            for i in range(1, n + 1)]


# ---------------------------------------------------------------- one review
def review(materials, rep):
    """rep = 1, 2 or 3 (replicate: seed and rescorer persona). Returns a dict with every stage's output."""
    seed = SEEDS[rep - 1]
    msgs = detect_messages(materials)
    candidates = None
    for max_tokens, pp in ((MAX_TOKENS['detect'], None), (MAX_TOKENS['detect_retry'], RETRY_PRESENCE_PENALTY)):
        try:
            found = json.loads(call(QWEN, msgs, SCHEMAS['findings'], seed, max_tokens, True, pp))
            candidates = [f for f in found.get('findings') or [] if isinstance(f, dict)]
            break
        except json.JSONDecodeError:
            continue
    if candidates is None:
        return {'rep': rep, 'error': 'detect: no parsable answer after one retry'}
    verdicts = []
    for _, model in REBUTTERS:
        if not candidates:
            verdicts.append([])
            continue
        try:
            verdicts.append(parse_verdicts(call(model, rebut_messages(materials, candidates), SCHEMAS['verdict'], seed,
                                                MAX_TOKENS['rebut']), len(candidates)))
        except json.JSONDecodeError:
            verdicts.append(None)
    keep = passed(len(candidates), verdicts)
    m3, f3, idx = rescore_messages(materials, rep, candidates, keep, verdicts)
    draws = []
    for off in RESCORE_OFFSETS:
        for _ in (1, 2):   # one retry with the same seed if the answer is not JSON
            try:
                j = json.loads(call(QWEN, m3, f3, seed + off, MAX_TOKENS['rescore'], True))
                draws.append({'Overall': j.get('Overall'), 'Decision': j.get('Decision'),
                              'confirmed': {w['id']: w['confirmed'] for w in j.get('Weaknesses') or []}})
                break
            except json.JSONDecodeError:
                continue
    ok = [d for d in draws if isinstance(d['Overall'], int)]
    final = {'Overall': statistics.median(d['Overall'] for d in ok),
             'Decision': 'Reject' if sum(d['Decision'] == 'Reject' for d in ok) * 2 > len(ok) else 'Accept'} if ok else None
    return {'rep': rep, 'candidates': candidates, 'verdicts': verdicts, 'passed': [i for i, k in enumerate(keep) if k],
            'rescore_draws': draws, 'final': final}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', default=['all'], help="variant ids from data/manifest.json, or 'all'")
    ap.add_argument('--reps', nargs='+', type=int, default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument('--out', default='runs/reviews.jsonl')
    ap.add_argument('--dry-run', action='store_true', help='write the detect prompt of each review, call nothing')
    a = ap.parse_args()
    manifest = json.loads((REPO / 'data/manifest.json').read_text())
    variants = list(manifest) if a.variants == ['all'] else a.variants
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for v in variants:
        materials = (REPO / manifest[v]['file']).read_text()
        for rep in a.reps:
            if a.dry_run:
                p = out.parent / f'{v}-rep{rep}.detect.prompt.txt'
                p.write_text('\n\n'.join(f"===== {m['role']} =====\n{m['content']}" for m in detect_messages(materials)))
                print('wrote', p)
                continue
            row = {'variant': v, **manifest[v], **review(materials, rep)}
            with out.open('a') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
            print(v, rep, row.get('final') or row.get('error'))


if __name__ == '__main__':
    main()
