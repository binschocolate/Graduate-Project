"""Recompute the proposed reviewer's (D) result tables from results/d_scores.csv. No model calls.

  AUC      P(defect-report Overall < CLEAN Overall), ties count 0.5, per report, then the mean of the 4 reports.
           95% interval: bootstrap 2,000 draws (seed 20261129); within each report the 3 CLEAN reviews and the
           defect variants are resampled with replacement.
  Reject   share of reviews whose final decision is Reject (>= 2 of 3 rescore draws), by number of defects k.
  Overall  mean final Overall (median of 3 draws), by k.
Usage: python3 results/evaluate.py [results/d_scores.csv]
"""
import csv
import random
import statistics as st
import sys
from pathlib import Path

REPORTS = ('wine', 'iris', 'digits', 'breast_cancer')
REPS = (1, 2, 3)
B_N, B_SEED = 2000, 20261129


def auc(clean, defect):
    pairs = [(c, d) for c in clean for d in defect]
    return sum(1.0 if d < c else 0.5 if d == c else 0.0 for c, d in pairs) / len(pairs)


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name('d_scores.csv'))
    rows = list(csv.DictReader(path.open()))
    score = {(r['variant'], int(r['rep'])): float(r['overall_median']) for r in rows}
    clean = {t: next(r['variant'] for r in rows if r['report'] == t and r['kind'] == 'clean') for t in REPORTS}

    def auc_t(t, reps, variants):
        return auc([score[(clean[t], r)] for r in reps], [score[(v, r)] for v in variants for r in REPS])

    for kind, title in (('defect', 'Defect reports (k = 2, 4, 6)'), ('new_defect', 'New defect types (generalization)')):
        V = {t: sorted({r['variant'] for r in rows if r['report'] == t and r['kind'] == kind}) for t in REPORTS}
        per = {t: auc_t(t, REPS, V[t]) for t in REPORTS}
        rnd, bs = random.Random(B_SEED), []
        for _ in range(B_N):
            draw = {t: ([rnd.choice(REPS) for _ in REPS], [rnd.choice(V[t]) for _ in V[t]]) for t in REPORTS}
            bs.append(sum(auc_t(t, *draw[t]) for t in REPORTS) / len(REPORTS))
        bs.sort()
        print(f'## {title}: AUC')
        print('  ' + '  '.join(f'{t} {per[t]:.2f}' for t in REPORTS)
              + f'  | mean {sum(per.values()) / len(REPORTS):.2f} [{bs[int(0.025 * B_N)]:.2f}, {bs[int(0.975 * B_N) - 1]:.2f}]')
    print('## Reject rate and mean Overall by k')
    for k in ('0', '2', '4', '6'):
        xs = [r for r in rows if r['kind'] in ('clean', 'defect') and r['k'] == k]
        rej = sum(r['decision'] == 'Reject' for r in xs)
        print(f'  k={k}: reject {rej}/{len(xs)} ({rej / len(xs):.0%}), mean Overall '
              f'{st.mean(float(r["overall_median"]) for r in xs):.2f}')


if __name__ == '__main__':
    main()
