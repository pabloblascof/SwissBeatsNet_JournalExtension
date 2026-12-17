"""S4X arms ``lejepa`` and ``sigreg``: LeJEPA with the 12 leads as views, and its SIGReg-only control.

Research note R1 (``docs/journal/research/R1_jepa.md``) design #2, "LeJEPA-leads" (section 3.2, B1),
and the control that separates LeJEPA's anti-collapse regulariser from its invariance term (DECISIONS.md
D-033, ``docs/journal/S4X_DESIGN.md``). Both are plugins (``src/objectives/plugins.py``) on the anchor's
masked reconstruction, continued from ``good_disco`` under the D-019 protocol; only the encoder is used
downstream.

Loss::

    lejepa (LeJEPALeads):  L = L_MAE + beta * [ (1 - lam) * pred + lam * SIGReg(p) ]
    sigreg (SIGRegOnly):   L = L_MAE + beta * lam * SIGReg(p)     # same SIGReg, same weight, no pred

    p_{b,l} = h_phi(c~_{b,l})       c~ = SEP token (token 0) of the masked pass the MAE already runs
    mu_b    = (1/12) sum_l p_{b,l}  the record centre over the 12 lead views, NOT detached (LeJEPA)
    pred    = mean over (b, l, k) of (mu_b - p_{b,l})_k^2

so ``lejepa - sigreg`` isolates the prediction (invariance) term exactly. The weights ``beta`` and
``lam`` are plugin_kwargs (hashed into ``config_sha``); the runner's top-level ``beta`` must stay 0.

``h_phi`` is LeJEPA's 3-layer projector (``MINIMAL.md``: torchvision ``MLP(D, [2048, 2048, K],
norm_layer=BatchNorm1d)``, K = 128): Linear-BN-ReLU-Linear-BN-ReLU-Linear over the B*12 lead views,
which share batch statistics as LeJEPA's views do. ``pred`` is averaged over the K projector dimensions
as well as over records and views: ``(centers - emb).square().mean()`` in LeJEPA's Algorithm 1, in
``MINIMAL.md`` and in R1's sketch. The paper's ``||mu - z||^2`` notation differs from its code by the
constant 1/K, and lam = 0.05 was set under the code's convention, so the code's convention is used.

SIGReg is LeJEPA's sketched Epps-Pulley test of ``p ~ N(0, I)``, a port of
``lejepa.multivariate.SlicingUnivariateTest(lejepa.univariate.EppsPulley(t_max=3, n_points=17),
num_slices=1024)`` (github.com/rbalestr-lab/lejepa; ``tests/test_s4x_lejepa.py`` checks equality when
the package is importable): directions are normalised Gaussian columns (uniform on the sphere), redrawn
every step from the run's seeded generator; per direction the statistic is
``N * int |phi_hat(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt`` by the trapezoid rule on 17 knots over [0, 3],
weights doubled because the integrand is even; the result is averaged over directions. It is computed
in float32 with autocast off (the runner calls ``step`` under bf16 autocast), as is the projector.
At the optimum the statistic is not 0 but its finite-sample bias ``sum_t w_t (1 - exp(-t^2))`` ~= 1.06,
for any N (:meth:`SlicedEppsPulley.expected_at_gaussian`); off it the statistic grows like N.

Placement (R1 section 3.0) -- **both arms use ``per_lead``**, R1's B1 ("Design 2 literal"; "the literal
LeJEPA" in S4X_DESIGN.md): LeJEPA's per-view form ``(1/12) sum_l SIGReg({p_{b,l}}_b)``, each lead's
distribution over records, one set of directions shared by the leads. It forbids dimensional collapse,
wrong scale and the common-mode offset that dominates the anchor's embeddings (D-034), but by design not
lead-invariance, which is the goal of the prediction term: lejepa tests "invariance without collapse",
sigreg the regulariser alone. ``lead_centred`` (R1's B1-LC, TC-LeWM transposed to leads) is implemented
and tested but not run in wave 1: ``SIGReg({m_b}_b) + lambda_r * SIGReg({r_{b,l}}_{b,l})`` with
``m_b = mean_l p_{b,l}`` and ``r_{b,l} = sqrt(12/11) (p_{b,l} - m_b)``, a separate unit budget for
record-common and lead-specific variance.

``diagnostics`` (``diagnostics.json["plugin"]``, init and final; in-run readings, never registry metrics)
evaluates the terms on the runner's held-out diagnostic batch with fixed directions and, for the masked
pass, a fixed mask draw (RNG forked, so the training streams are untouched), on a copy of the projector
using the batch's own statistics: per-lead and lead-centred SIGReg, the prediction term and the centred
geometry of p, for the full view (what the head reads) and the masked pass (what the loss sees), plus
the per-lead SIGReg of the raw and of the per-dimension standardised full-view CLS.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn

from src.objectives.masking import anchor_masked_forward
from src.objectives.model import encode_per_lead_tokens
from src.objectives.plugins import ObjectivePlugin

N_LEADS = 12
PLACEMENTS = ("per_lead", "lead_centred")
TOKENS = ("masked_sep", "masked_mean")
#: Fixed seeds of the diagnostic batch's directions and patch masks (the same draw at init and final).
DIAG_SLICE_SEED = 1234
DIAG_MASK_SEED = 0


# --------------------------------------------------------------------------
# SIGReg (LeJEPA's sliced Epps-Pulley statistic)
# --------------------------------------------------------------------------


class SlicedEppsPulley(nn.Module):
    """``SlicingUnivariateTest(EppsPulley(t_max, knots), num_slices=n_slices)`` without the DDP plumbing.

    ``statistic(x, a)`` takes samples ``x [..., N, K]`` (leading dims are independent batches, e.g.
    leads) and unit directions ``a [K, S]`` and returns ``[..., S]``; ``forward`` averages that over
    everything, like the reference's ``reduction='mean'``. The directions are drawn by :meth:`directions`
    so the caller owns the generator (the runner's seeded one in training)."""

    def __init__(self, n_slices: int = 1024, knots: int = 17, t_max: float = 3.0) -> None:
        super().__init__()
        if int(n_slices) < 1:
            raise ValueError(f"n_slices must be >= 1, got {n_slices}")
        if int(knots) < 3 or int(knots) % 2 == 0:
            raise ValueError(f"knots must be odd and >= 3 (lejepa asserts odd), got {knots}")
        if not float(t_max) > 0:
            raise ValueError(f"t_max must be > 0, got {t_max}")
        self.n_slices, self.knots, self.t_max = int(n_slices), int(knots), float(t_max)
        t = torch.linspace(0, self.t_max, self.knots, dtype=torch.float32)
        dt = self.t_max / (self.knots - 1)
        w = torch.full((self.knots,), 2 * dt, dtype=torch.float32)
        w[[0, -1]] = dt  # trapezoid on [0, t_max]; interior points doubled for the mirrored half
        phi = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("weights", w * phi, persistent=False)

    def directions(self, dim: int, generator: torch.Generator | None = None, device=None) -> torch.Tensor:
        """``[dim, n_slices]`` unit columns. Drawn on the CPU (the runner's generator is a CPU one)."""
        a = torch.randn(int(dim), self.n_slices, generator=generator, dtype=torch.float32)
        a = a / a.norm(p=2, dim=0, keepdim=True)
        return a.to(device) if device is not None else a

    def statistic(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        n = x.shape[-2]
        xt = (x.float() @ a.float()).unsqueeze(-1) * self.t  # [..., N, S, T]
        err = (xt.cos().mean(-3) - self.phi).square() + xt.sin().mean(-3).square()  # [..., S, T]
        return (err @ self.weights) * n  # [..., S]

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.statistic(x, a).mean()

    def expected_at_gaussian(self) -> float:
        """E[statistic] for N i.i.d. N(0, 1) samples, any N: ``sum_t w_t (1 - exp(-t^2))`` (~1.06)."""
        return float((self.weights * (1.0 - torch.exp(-self.t.square()))).sum())


def per_lead_sigreg(sig: SlicedEppsPulley, p: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """LeJEPA's per-view SIGReg with leads as views: ``(1/L) sum_l SIGReg({p_{b,l}}_b)``, ``p [B, L, K]``."""
    return sig(p.transpose(0, 1), a)


def lead_centred_parts(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``p [B, L, K]`` -> ``(m [B, K], r [B, L, K])``: the lead mean and the residual scaled by
    ``sqrt(L / (L - 1))`` so i.i.d. N(0, I) leads give a unit-variance residual (R1 section 3.0)."""
    n = p.shape[1]
    if n < 2:
        raise ValueError("the lead-centred decomposition needs at least 2 leads")
    m = p.mean(1)
    r = math.sqrt(n / (n - 1)) * (p - m.unsqueeze(1))
    return m, r


def lead_centred_sigreg(
    sig: SlicedEppsPulley, p: torch.Tensor, a: torch.Tensor, lambda_r: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """R1's LC-SIGReg: ``SIGReg({m_b}) + lambda_r * SIGReg({r_{b,l}})``; returns (total, common, residual)."""
    m, r = lead_centred_parts(p)
    common = sig(m, a)
    resid = sig(r.reshape(-1, r.shape[-1]), a)
    return common + float(lambda_r) * resid, common, resid


def lead_centre_prediction(p: torch.Tensor) -> torch.Tensor:
    """LeJEPA's prediction term with the leads as views: ``mean (mu_b - p_{b,l})^2`` over records,
    views and projector dimensions; the centre is not detached. Equals ``1/(2 L^2 K)`` times the mean
    over records of the summed squared distances between all ordered lead pairs (R1 section 3.2)."""
    mu = p.mean(1, keepdim=True)
    return (mu - p).square().mean()


# --------------------------------------------------------------------------
# Projector
# --------------------------------------------------------------------------


class LeJEPAProjector(nn.Module):
    """LeJEPA's 3-layer projector, ``D -> H -> H -> K`` with BatchNorm + ReLU after the first two layers
    (``torchvision.ops.MLP(D, [H, H, K], norm_layer=BatchNorm1d)`` minus its no-op dropouts, with the same
    default initialisation). ``[B, L, D] -> [B, L, K]``; BatchNorm runs over the B*L rows."""

    def __init__(self, dim: int = 768, hidden: int = 2048, out: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Linear(hidden, out),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, n, d = z.shape
        return self.net(z.reshape(b * n, d)).reshape(b, n, -1)


# --------------------------------------------------------------------------
# Plugins
# --------------------------------------------------------------------------


def _geometry(p: torch.Tensor) -> dict[str, float]:
    """D-034 centred geometry of ``p [B, L, K]`` (``pretrain.centred_geometry``) under this module's keys."""
    from src.objectives.pretrain import centred_geometry  # local: pretrain imports the plugin machinery

    g = centred_geometry(p)
    return {"centred_cos": g["cos"], "lead_specific_share": g["share"], "anisotropy": g["anisotropy"]}


class LeJEPALeads(ObjectivePlugin):
    """S4X arm ``lejepa``: ``L_MAE + beta * [(1 - lam) * pred + lam * SIGReg(p)]`` (module docstring)."""

    #: Whether the prediction (invariance) term enters the loss. ``SIGRegOnly`` sets it False.
    PREDICTION = True

    def __init__(
        self,
        cfg: Any,
        arch: dict,
        encoder: nn.Module,
        *,
        beta: float = 1.0,
        lam: float = 0.05,
        placement: str = "per_lead",
        lambda_r: float | None = None,
        token: str = "masked_sep",
        proj_dim: int = 128,
        proj_hidden: int = 2048,
        n_slices: int = 1024,
        knots: int = 17,
        t_max: float = 3.0,
    ) -> None:
        super().__init__(cfg, arch, encoder)
        if float(getattr(cfg, "beta", 0.0)) != 0.0:
            raise ValueError(f"{type(self).__name__}: the weights live in plugin_kwargs (beta, lam); "
                             f"the runner's top-level beta must be 0, got {cfg.beta}")
        if not float(beta) >= 0.0:
            raise ValueError(f"beta must be >= 0, got {beta}")
        if not 0.0 <= float(lam) <= 1.0:
            raise ValueError(f"lam must be in [0, 1], got {lam}")
        if placement not in PLACEMENTS:
            raise ValueError(f"placement must be one of {PLACEMENTS}, got {placement!r}")
        if placement == "per_lead" and lambda_r is not None:
            raise ValueError("lambda_r applies to placement lead_centred only")
        if placement == "lead_centred":
            if lambda_r is None:
                raise ValueError("placement lead_centred needs an explicit lambda_r (it enters config_sha)")
            if not float(lambda_r) >= 0.0:
                raise ValueError(f"lambda_r must be >= 0, got {lambda_r}")
        if token not in TOKENS:
            raise ValueError(f"token must be one of {TOKENS}, got {token!r}")
        if int(proj_dim) < 1 or int(proj_hidden) < 1:
            raise ValueError("proj_dim and proj_hidden must be >= 1")
        self.beta = float(beta)
        self.lam = float(lam)
        self.placement = placement
        self.lambda_r = None if lambda_r is None else float(lambda_r)
        self.token = token
        self.proj_dim = int(proj_dim)
        self.projector = LeJEPAProjector(int(self.arch["embed_dim"]), int(proj_hidden), self.proj_dim)
        self.sigreg = SlicedEppsPulley(n_slices, knots, t_max)
        self._hparams = {"beta": self.beta, "lam": self.lam, "placement": placement, "lambda_r": self.lambda_r,
                         "token": token, "proj_dim": self.proj_dim, "proj_hidden": int(proj_hidden),
                         "n_slices": int(n_slices), "knots": int(knots), "t_max": float(t_max),
                         "prediction_in_loss": bool(self.PREDICTION)}

    # ---- pieces ---------------------------------------------------------

    def features(self, tokens: torch.Tensor) -> torch.Tensor:
        """``[B, L, T, D] -> [B, L, D]``: the SEP token (token 0) or the mean over the pass's tokens."""
        return tokens[:, :, 0] if self.token == "masked_sep" else tokens.mean(2)

    def regulariser(self, p: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.placement == "per_lead":
            return per_lead_sigreg(self.sigreg, p, a), {}
        total, common, resid = lead_centred_sigreg(self.sigreg, p, a, self.lambda_r)
        return total, {"sigreg_common": common, "sigreg_resid": resid}

    def terms(
        self, h: torch.Tensor, generator: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """``(p, pred, reg, parts)`` from ``h [B, L, D]``, all float32 with autocast off. ``pred`` carries
        a gradient only when it enters the loss (``PREDICTION``); otherwise it is a monitor."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            p = self.projector(h.float())
            a = self.sigreg.directions(p.shape[-1], generator, p.device)
            reg, parts = self.regulariser(p, a)
            if self.PREDICTION:
                pred = lead_centre_prediction(p)
            else:
                with torch.no_grad():
                    pred = lead_centre_prediction(p.detach())
        return p, pred, reg, parts

    def weighted(self, pred: torch.Tensor, reg: torch.Tensor) -> torch.Tensor:
        """The term added to ``L_MAE``."""
        if self.PREDICTION:
            return self.beta * ((1.0 - self.lam) * pred + self.lam * reg)
        return self.beta * self.lam * reg

    # ---- hook -----------------------------------------------------------

    def step(self, encoder, x, beta, generator, *, rows=None, targets=None, progress=0.0):
        out = anchor_masked_forward(encoder, x, self.mask_ratio)
        recon = out["loss"]
        p, pred, reg, parts = self.terms(self.features(out["tokens"]), generator)
        with torch.autocast(device_type=x.device.type, enabled=False):
            align = self.weighted(pred, reg)
            loss = recon.float() + align
        with torch.no_grad():
            pd = p.detach()
            comps = {
                "recon": float(recon.detach()),
                "align": float(align.detach()),
                "pred": float(pred.detach()),
                "sigreg": float(reg.detach()),
                # per (lead, dim) over the batch's records: SIGReg drives these to 1 and 0
                "proj_std": float(pd.std(0).mean()),
                "proj_offset_rms": float(pd.mean(0).square().mean().sqrt()),
            }
            comps.update({k: float(v.detach()) for k, v in parts.items()})
        return loss, comps

    @torch.no_grad()
    def diagnostics(self, encoder: nn.Module, x: torch.Tensor) -> dict[str, Any]:
        was_training = encoder.training
        encoder.eval()
        dev = x.device
        proj = copy.deepcopy(self.projector).train()  # batch statistics; the live running stats stay untouched
        a = self.sigreg.directions(self.proj_dim, torch.Generator().manual_seed(DIAG_SLICE_SEED), dev)
        out: dict[str, Any] = {"hparams": dict(self._hparams), "n_records": int(x.shape[0]),
                               "sigreg_expected_at_gaussian": self.sigreg.expected_at_gaussian()}
        with torch.autocast(device_type=dev.type, enabled=False):
            full = encode_per_lead_tokens(encoder, x, 0.0).tokens.float()
            with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
                torch.manual_seed(DIAG_MASK_SEED)
                masked = encode_per_lead_tokens(encoder, x, self.mask_ratio).tokens.float()
            for view, tok in (("full", full), ("masked", masked)):
                p = proj(self.features(tok))
                _, common, resid = lead_centred_sigreg(self.sigreg, p, a, 1.0)
                out[view] = {
                    "sigreg_per_lead": float(per_lead_sigreg(self.sigreg, p, a)),
                    "sigreg_lc_common": float(common),
                    "sigreg_lc_resid": float(resid),
                    "pred": float(lead_centre_prediction(p)),
                    "proj_std": float(p.std(0).mean()),
                    "proj_offset_rms": float(p.mean(0).square().mean().sqrt()),
                    **_geometry(p),
                }
            cls = full[:, :, 0]  # [B, L, D]: the token the head reads
            a_cls = self.sigreg.directions(cls.shape[-1], torch.Generator().manual_seed(DIAG_SLICE_SEED + 1), dev)
            std = (cls - cls.mean(0, keepdim=True)) / cls.std(0, keepdim=True).clamp_min(1e-6)
            out["cls_full_sigreg_per_lead_raw"] = float(per_lead_sigreg(self.sigreg, cls, a_cls))
            out["cls_full_sigreg_per_lead_standardised"] = float(per_lead_sigreg(self.sigreg, std, a_cls))
        if was_training:
            encoder.train()
        return out


class SIGRegOnly(LeJEPALeads):
    """S4X control ``sigreg``: ``L_MAE + beta * lam * SIGReg(p)`` -- the lejepa arm's SIGReg at the same
    weight with no prediction term (the prediction term is still logged, as a monitor)."""

    PREDICTION = False


__all__ = [
    "LeJEPALeads", "SIGRegOnly", "SlicedEppsPulley", "LeJEPAProjector", "per_lead_sigreg",
    "lead_centred_parts", "lead_centred_sigreg", "lead_centre_prediction", "PLACEMENTS", "TOKENS",
]
