"""Registration-v3 section 6 basis (ii): the fitted demographics score on a cohort simulated from ELSA-Brasil's
published class summaries (inputs as scripts/experiments/s9_flaws_leaderboard.py ELSA_AGE; sex shares from Jidling
et al. 2023 Table 2). A calculation, not a measurement; writes no registry row.

    python scripts/experiments/demographics_elsa_calc.py
"""
import json, sys, numpy as np
sys.path.insert(0, '.')
from src.eval import metrics as M
from scripts.container.fit_demographics_final import logit_from_params
p = json.load(open('results/final/demographics_allfolds/demographics.json'))
rng = np.random.default_rng(0)
def draw(n, mu, sd, pm):
    a = np.empty(0)
    while a.size < n:
        x = np.round(rng.normal(mu, sd, 4 * n)); a = np.concatenate([a, x[(x >= 35) & (x <= 74)]])
    a = a[:n]; s = (rng.random(n) < pm).astype(float)
    return np.stack([a, a ** 2, s], 1)
res = {}
for variant, (pm_pos, pm_neg) in {"published_sex": (0.596, 0.452), "sex_ignored": (0.5, 0.5)}.items():
    au, tp = [], []
    for r in range(20):
        Xp, Xn = draw(280, 57.4, 9.1, pm_pos), draw(13459, 52.1, 9.2, pm_neg)
        s = logit_from_params(p, np.vstack([Xp, Xn])); y = np.r_[np.ones(280), np.zeros(13459)]
        au.append(M.auroc(y, s)); tp.append(M.challenge_score_fast(y, s, num_permutations=200))
    res[variant] = {k: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in (("auroc", au), ("tpr_at_5", tp))}
print(json.dumps(res, indent=1))
