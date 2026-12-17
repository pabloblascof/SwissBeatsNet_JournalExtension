"""H6 ``attnpool``'s reported diagnostics (S4C_IMPROVE.md amendment B3), computed while the scored fold is scored.

The quantities are per record, from the head's attention weights ``a [L, M, T]`` over the valid tokens:

* the attention entropy of lead ``l``: ``mean_m (-sum_t a log a)`` in nats. It is also normalised by
  ``log(n_valid)``, where 1 means uniform;
* the edge mass: on records whose mask removes patches (padded, short records), the share of attention on
  the two valid patches next to the mask. These are the first and last valid patch tokens, averaged over
  leads and queries. The uniform reference is ``2 / n_valid``. Mass well above it would mean the head leans
  on the boundary that the duration leak lives at (constraint 3, D-035).

Rows go to eval set ``S4C_attnpool`` with metrics ``entropy_lead00`` .. ``entropy_lead11``, ``entropy_mean``,
``entropy_norm_mean``, ``edge_mass`` and ``edge_mass_uniform``. Intervals are a 1000x bootstrap of records.
"""

from __future__ import annotations

import numpy as np
import torch

from src.eval import metrics as M
from src.eval.report import ScalarResult, parallel_replicates

EVAL_SET = "S4C_attnpool"


@torch.no_grad()
def predict_with_attention(head, feats, device="cpu", batch_size: int = 256) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """``(logits [n], per-record diagnostics)`` for token features ``feats [n, L, T, D + 1]``."""
    device = torch.device(device)
    head = head.to(device).eval()
    n = int(feats.shape[0])
    logits = np.empty(n, dtype=np.float32)
    ent = np.empty((n, head.n_leads), dtype=np.float64)
    ent_norm = np.empty((n, head.n_leads), dtype=np.float64)
    edge = np.full(n, np.nan)
    edge_u = np.full(n, np.nan)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        x = torch.from_numpy(np.asarray(feats[s:e], dtype=np.float32)).to(device)
        tok, valid, a = head.attention(x)  # a [b, L, M, T]
        p = torch.einsum("blmt,bltd->bld", a, tok) / head.n_queries
        logits[s:e] = torch.cat([h(p[:, i, :]) for i, h in enumerate(head.leads)], dim=1).mean(dim=1).float().cpu().numpy()
        a64 = a.double()
        h = -(a64 * torch.where(a64 > 0, a64.log(), torch.zeros_like(a64))).sum(-1).mean(-1)  # [b, L]
        nv = valid.sum(-1).double()  # [b]
        ent[s:e] = h.cpu().numpy()
        ent_norm[s:e] = (h / torch.log(nv)[:, None]).cpu().numpy()
        v = valid.cpu().numpy()
        am = a64.mean(dim=(1, 2)).cpu().numpy()  # [b, T]: mean over leads and queries
        for i in range(e - s):
            patches = np.flatnonzero(v[i, 1:-1]) + 1
            if len(patches) == v.shape[1] - 2 or len(patches) == 0:
                continue  # no masked patch: no edge
            edge[s + i] = am[i, patches[0]] + am[i, patches[-1]]
            edge_u[s + i] = 2.0 / v[i].sum()
    return logits, {"entropy": ent, "entropy_norm": ent_norm, "edge_mass": edge, "edge_mass_uniform": edge_u}


def summarise(diag: dict[str, np.ndarray], seed: int, n_bootstrap: int = M.N_BOOTSTRAP) -> list[ScalarResult]:
    ent, ent_n = diag["entropy"], diag["entropy_norm"]
    edge, edge_u = diag["edge_mass"], diag["edge_mass_uniform"]
    padded = np.isfinite(edge)
    cols = {f"entropy_lead{l:02d}": ent[:, l] for l in range(ent.shape[1])}
    cols["entropy_mean"] = ent.mean(axis=1)
    cols["entropy_norm_mean"] = ent_n.mean(axis=1)
    out = []
    for name, v in cols.items():
        out.append(_mean_result(name, v, seed, n_bootstrap, f"{EVAL_SET}: {name}; mean over the scored fold's "
                                f"{len(v)} records (attention entropy in nats, mean over queries)"))
    if padded.any():
        for name, v in (("edge_mass", edge[padded]), ("edge_mass_uniform", edge_u[padded])):
            out.append(_mean_result(name, v, seed, n_bootstrap,
                                    f"{EVAL_SET}: {name}; attention share on the two valid patches next to the "
                                    f"mask, mean over leads and queries, over the {int(padded.sum())} records "
                                    "whose mask removes patches"))
    return out


def _mean_result(name: str, v: np.ndarray, seed: int, n_bootstrap: int, note: str) -> ScalarResult:
    v = np.asarray(v, dtype=np.float64)
    point = float(v.mean())
    reps = np.asarray(parallel_replicates(lambda _b, rng: float(v[rng.integers(0, len(v), len(v))].mean()),
                                          n_bootstrap, seed), dtype=float)
    lo, hi = (float(x) for x in np.percentile(reps, [2.5, 97.5]))
    return ScalarResult(metric=name, value=point, ci_low=min(lo, point), ci_high=max(hi, point), n_total=int(len(v)),
                        notes=f"{note}; interval {n_bootstrap}x bootstrap of records")


__all__ = ["EVAL_SET", "predict_with_attention", "summarise"]
