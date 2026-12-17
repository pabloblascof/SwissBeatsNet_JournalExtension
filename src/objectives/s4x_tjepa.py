"""S4X arm ``tjepa``: T-JEPA-MAE (research note R1, design #1; DECISIONS.md D-033).

The anchor's masked autoencoder plus latent targets from an EMA teacher, run
through the plugin hook (:mod:`src.objectives.plugins`). R1 section 3.4, arm
D1 (the anchor's random rho = 0.9 patch masks, so there is no masking confound
against the S4.1 ``none`` control)::

    L = L_MAE + beta_T * L_T + beta_G * L_G + lambda * LC-SIGReg(h_phi(c~))

``L_MAE``
    The anchor's masked-patch MSE, unchanged: ``encode_per_lead_tokens`` ->
    ``decode_per_lead_tokens`` -> ``ST_MEM.forward_loss``, the three calls
    ``masking.anchor_masked_forward`` makes. They are called directly because
    the predictor also needs ``ids_restore``.

``L_T``: within-lead latent targets
    The EMA teacher is a copy of the encoder taken when the plugin is built,
    i.e. ``good_disco``. It is never trained by the optimiser
    (``requires_grad=False``) and is updated after every optimiser step as
    ``theta_bar <- tau * theta_bar + (1 - tau) * theta``, with tau going from
    0.999 to 1.0 on a cosine over the run (R1 section 3.0; I-JEPA, V-JEPA and
    data2vec 2.0 use 0.996, 0.998 and 0.9998; our run is short and starts
    converged).

    The teacher encodes the *full, unmasked* lead (``mask_ratio = 0``). Its
    final-layer tokens (K = 1) are normalised by a non-affine LayerNorm over
    channels, ``Y = LN(H_teacher)`` (R1: the teacher's SEP carries the common
    offset, and without normalisation a few directions would dominate the L2).

    A small per-lead predictor ``g_omega`` predicts Y at the *masked* patches.
    It is ST-MEM's decoder at 384-d (4 blocks, 6 heads of 64, MLP ratio 4) with
    a 768-d latent head. The lead's visible student tokens are projected, mask
    tokens are inserted and unshuffled with ``ids_restore``, and fixed sin-cos
    positions (zero at the two SEPs) are added, exactly as in
    ``ST_MEM.forward_decoder``. Leads are folded into the batch, so a lead
    cannot attend to another lead. The loss is::

        L_T = sum_{b,l,t} M_blt ||Y^_blt - Y_blt||^2 / (768 * sum M)

``L_G``: SEP-token latent target
    A linear head ``q_psi`` on the student's *masked-view* SEP token ``c~``
    regresses the teacher's *full-view* SEP token, ``LN(c_bar)``, averaged over
    records, leads and channels. This is data2vec 2.0's CLS loss done per lead,
    and MSN's masked-view -> full-view matching.

    It puts a term on the token the downstream head reads. The downstream
    features are the per-lead CLS = left SEP, and D-024 showed that a term on
    masked, pooled tokens need not reach that token.

``LC-SIGReg``: lead-centred SIGReg (R1 section 3.0)
    SIGReg is LeJEPA's Epps-Pulley test of N(0, I) on random 1-D projections
    (Balestriero & LeCun, arXiv 2511.08544, Definition 2). The port is of the
    released ``MINIMAL.md``: window ``exp(-t^2/2)`` on ``t`` in [0, 3], 17
    trapezoid knots, weights doubled by symmetry, times N, averaged over
    slices. Slice directions are resampled on every call from the runner's
    seeded generator, so runs are deterministic.

    It is applied to ``p = h_phi(c~)``, where ``h_phi`` is LeJEPA's 3-layer BN
    projector 768 -> 2048 -> 2048 -> 128. With ``m_b = mean_l p_bl`` and
    ``r_bl = sqrt(12/11) (p_bl - m_b)``::

        LC-SIGReg = SIGReg({m_b}_b) + lambda_r * SIGReg({r_bl}_{b,l})

    Record-level and lead-specific variance each get their own unit budget.
    This is TC-LeWM's temporal centring (arXiv 2607.26924) transposed to
    leads. SIGReg, the projector and every loss reduction run in float32 with
    autocast off; the encoder, teacher and predictor run under the runner's
    bf16 autocast.

Weights (R1 sections 3.0 and 3.4)
    ``beta_T`` is scaled so that ``beta_T * L_T ~= L_MAE`` at step 0, and
    ``lambda`` so that ``lambda * LC-SIGReg ~= 0.1-0.2 x L_MAE`` at step 0
    (we take 0.15). Both are calibrated once on real training-pool batches
    and frozen as constants in ``configs/s4x/tjepa.yaml``'s ``plugin_kwargs``,
    so they enter ``config_sha``. ``beta_G = 0.1``, ``lambda_r = 1``.
    ``beta_T`` and ``sigreg_lambda`` have no defaults: a config must state
    them.

Initialisation (our choice; R1 does not specify it)
    The output layers of ``g_omega`` and ``q_psi`` are zero-initialised.

    * At step 0 ``L_T = L_G = 1`` exactly, because the LN targets have unit
      mean square.
    * No gradient reaches the ``good_disco`` encoder through an untrained head
      (the LP-FT concern).
    * The heads still learn from the first step (Adam), and the encoder's
      latent-target gradient grows as they do.

    Everything else follows ST-MEM's ``initialize_weights``.

Saved artefacts
    ``encoder.pt`` is the student, and it is what ``src/data/features.py``
    reads, unchanged in shape. ``aux.pt`` holds the predictor, the SEP head,
    the projector and the EMA counters. The teacher is left out, because it is
    an EMA of weights already in ``encoder.pt``.

Diagnostics (``diagnostics.json['init'|'final']['plugin']``)
    * The components on the held-out diagnostic batch, with a fixed patch mask
      and fixed slices, so init and final are comparable.
    * Their weighted sizes against ``L_MAE``: does SIGReg dominate?
    * Teacher-student parameter distance.
    * Full-view SEP agreement between student and teacher, and each one's
      drift since init.
    * The teacher's centred CLS geometry.
    * LC-SIGReg of the per-dimension standardised full-view SEP: how Gaussian
      the head's input is.

References: I-JEPA (arXiv 2301.08243), V-JEPA (2404.08471), data2vec 2.0
(2212.07525), MSN (2204.07141), LeJEPA (2511.08544), TC-LeWM (2607.26924),
ST-MEM (the backbone). No 2025 Challenge-winner component is used (D-027).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.objectives.model import decode_per_lead_tokens, encode_per_lead_tokens, ensure_mm_mae_on_path
from src.objectives.plugins import ObjectivePlugin

#: ST_MEM members that only the MAE decoder uses. The teacher runs
#: ``forward_encoder`` alone, so they are dropped from its copy.
TEACHER_DROP = ("to_decoder_embedding", "decoder_blocks", "decoder_norm", "decoder_head", "mask_embedding",
                "decoder_pos_embed")

#: Seed of the diagnostic batch's patch mask and slice directions. The global
#: RNG is forked around its use, so training draws are untouched.
DIAG_SEED = 1234

EMA_SCHEDULES = ("cosine", "linear")


# --------------------------------------------------------------------------
# SIGReg (LeJEPA, Epps-Pulley on random 1-D projections)
# --------------------------------------------------------------------------


def epps_pulley(u: torch.Tensor, knots: int = 17, t_max: float = 3.0) -> torch.Tensor:
    """Epps-Pulley statistic of every column of ``u [N, S]`` against N(0, 1) -> ``[S]``.

    ``N * integral_{-t_max}^{t_max} |phi_hat(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt``,
    where ``phi_hat`` is the empirical characteristic function. It uses the
    trapezoid rule on ``[0, t_max]`` doubled by symmetry (the integrand is
    even), as in LeJEPA's ``MINIMAL.md``. Its expectation under N(0, 1) is
    ``~ sqrt(2 pi) - sqrt(2 pi / 3) = 1.06`` for any N; it grows as O(N) away
    from it. Float32.
    """
    if u.dim() != 2:
        raise ValueError(f"epps_pulley expects [N, S], got {tuple(u.shape)}")
    if knots < 2 or t_max <= 0:
        raise ValueError("need knots >= 2 and t_max > 0")
    u = u.float()
    t = torch.linspace(0.0, float(t_max), int(knots), device=u.device, dtype=torch.float32)
    dt = float(t_max) / (int(knots) - 1)
    w = torch.full((int(knots),), 2.0 * dt, device=u.device, dtype=torch.float32)
    w[0] = dt
    w[-1] = dt
    phi = torch.exp(-0.5 * t.square())
    w = w * phi
    xt = u.unsqueeze(-1) * t  # [N, S, T]
    err = (xt.cos().mean(0) - phi).square() + xt.sin().mean(0).square()  # [S, T]
    return (err @ w) * u.shape[0]


def random_directions(dim: int, n_slices: int, generator: torch.Generator | None, device) -> torch.Tensor:
    """``[dim, n_slices]`` unit vectors, uniform on the sphere.

    They are drawn on the CPU, because the runner's generator is a CPU one.
    """
    a = torch.randn(int(dim), int(n_slices), generator=generator, dtype=torch.float32)
    a = a / a.norm(dim=0, keepdim=True).clamp_min(1e-12)
    return a.to(device)


def sigreg(p: torch.Tensor, generator: torch.Generator | None = None, n_slices: int = 1024, knots: int = 17,
           t_max: float = 3.0) -> torch.Tensor:
    """SIGReg (LeJEPA Definition 2) of ``p [N, K]``.

    It is the Epps-Pulley statistic averaged over ``n_slices`` random
    directions, which are resampled on every call. It is computed in float32
    with autocast off.
    """
    if p.dim() != 2:
        raise ValueError(f"sigreg expects [N, K], got {tuple(p.shape)}")
    with torch.autocast(device_type=p.device.type, enabled=False):
        p = p.float()
        a = random_directions(p.shape[1], n_slices, generator, p.device)
        return epps_pulley(p @ a, knots, t_max).mean()


def lc_sigreg(p: torch.Tensor, generator: torch.Generator | None = None, lambda_r: float = 1.0,
              **kw: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Lead-centred SIGReg of ``p [B, L, K]`` (R1 section 3.0).

    ``m_b = mean_l p_bl`` and ``r_bl = sqrt(L/(L-1)) (p_bl - m_b)``; the
    factor gives i.i.d. N(0, I) leads a unit-variance residual. Returns
    ``(SIGReg(m) + lambda_r * SIGReg(r), SIGReg(m), SIGReg(r))``.
    """
    if p.dim() != 3 or p.shape[1] < 2:
        raise ValueError(f"lc_sigreg expects [B, L>=2, K], got {tuple(p.shape)}")
    with torch.autocast(device_type=p.device.type, enabled=False):
        p = p.float()
        b, n_leads, k = p.shape
        m = p.mean(1)
        r = (p - m.unsqueeze(1)) * math.sqrt(n_leads / (n_leads - 1))
        s_m = sigreg(m, generator, **kw)
        s_r = sigreg(r.reshape(b * n_leads, k), generator, **kw)
        return s_m + float(lambda_r) * s_r, s_m, s_r


# --------------------------------------------------------------------------
# Modules
# --------------------------------------------------------------------------


def _st_mem_init(m: nn.Module) -> None:
    """``ST_MEM._init_weights``: xavier-uniform Linear with zero bias; LayerNorm and BN at (1, 0)."""
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
        if m.weight is not None:
            nn.init.ones_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class LatentPredictor(nn.Module):
    """``g_omega``: ST-MEM's MAE decoder at ``dim`` wide, with an ``out_dim`` latent head, applied per lead.

    ``forward(tokens [B, L, T, D], ids_restore [B, L, n]) -> [B, L, n, out_dim]``.
    ``T = n_visible + 2`` (SEP, visible patches, SEP), as returned by
    ``encode_per_lead_tokens``. Leads are folded into the batch, so there is
    no cross-lead attention. ``dim_head`` is 64 as in ST-MEM's decoder blocks.
    """

    def __init__(self, embed_dim: int, num_patches: int, dim: int = 384, depth: int = 4, heads: int = 6,
                 mlp_ratio: int = 4, out_dim: int | None = None, dim_head: int = 64, qkv_bias: bool = True):
        super().__init__()
        ensure_mm_mae_on_path()
        from networks.st_mem import get_1d_sincos_pos_embed  # noqa: WPS433 -- anchor code, path-dependent
        from networks.vit import TransformerBlock  # noqa: WPS433

        if dim % 2:
            raise ValueError("predictor dim must be even (sin-cos positions)")
        self.num_patches = int(num_patches)
        self.embed = nn.Linear(embed_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        pos = get_1d_sincos_pos_embed(dim, self.num_patches, sep_embed=True).float().unsqueeze(0)
        self.register_buffer("pos_embed", pos, persistent=False)  # fixed; ST-MEM's decoder_pos_embed recipe
        self.blocks = nn.ModuleList(
            TransformerBlock(input_dim=dim, output_dim=dim, hidden_dim=dim * int(mlp_ratio), heads=heads,
                             dim_head=dim_head, qkv_bias=qkv_bias)
            for _ in range(int(depth))
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, int(out_dim or embed_dim))
        self.apply(_st_mem_init)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.zeros_(self.head.weight)  # zero-init output (module docstring)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        b, n_leads, t, _ = tokens.shape
        n = ids_restore.shape[-1]
        if n != self.num_patches or t > n + 2:
            raise ValueError(f"tokens {tuple(tokens.shape)} / ids_restore {tuple(ids_restore.shape)} "
                             f"do not fit {self.num_patches} patches")
        x = self.embed(tokens.reshape(b * n_leads, t, tokens.shape[-1]))  # [(b l), t, d]
        d = x.shape[-1]
        # Append mask tokens and unshuffle, without the SEPs (ST_MEM.forward_decoder).
        fill = self.mask_token.expand(b * n_leads, n + 2 - t, d)
        body = torch.cat([x[:, 1:-1], fill.to(x.dtype)], dim=1)
        body = torch.gather(body, 1, ids_restore.reshape(b * n_leads, n, 1).expand(-1, -1, d))
        body = body + self.pos_embed[:, 1:n + 1]
        left = x[:, :1] + self.pos_embed[:, :1]
        right = x[:, -1:] + self.pos_embed[:, -1:]
        x = torch.cat([left, body, right], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.head(self.norm(x))
        return x[:, 1:-1].reshape(b, n_leads, n, x.shape[-1])


class BNProjector(nn.Sequential):
    """``h_phi``: LeJEPA's 3-layer projector, Linear-BN-ReLU x 2 then Linear. ``[N, D] -> [N, K]``."""

    def __init__(self, in_dim: int, hidden: int = 2048, out_dim: int = 128):
        super().__init__(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, out_dim),
        )
        self.apply(_st_mem_init)


def make_teacher(encoder: nn.Module) -> nn.Module:
    """A frozen copy of ``encoder`` with the MAE decoder removed, in eval mode."""
    teacher = copy.deepcopy(encoder)
    for name in TEACHER_DROP:
        if hasattr(teacher, name):
            delattr(teacher, name)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


def _matched_parameters(teacher: nn.Module, student: nn.Module) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """The teacher's parameters and the student's parameters of the same name, in the same order."""
    s = dict(student.named_parameters())
    tp, sp = [], []
    for name, p in teacher.named_parameters():
        if name not in s:
            raise KeyError(f"teacher parameter {name!r} has no student counterpart")
        tp.append(p)
        sp.append(s[name].detach())
    return tp, sp


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, tau: float) -> None:
    """``theta_bar <- tau * theta_bar + (1 - tau) * theta``, over every teacher parameter."""
    if not 0.0 <= tau <= 1.0:
        raise ValueError(f"tau must be in [0, 1], got {tau}")
    if tau == 1.0:
        return
    tp, sp = _matched_parameters(teacher, student)
    torch._foreach_lerp_(tp, sp, 1.0 - float(tau))


@torch.no_grad()
def teacher_student_distance(teacher: nn.Module, student: nn.Module) -> float:
    """``||theta_bar - theta|| / ||theta||`` over the teacher's parameters."""
    tp, sp = _matched_parameters(teacher, student)
    num = sum(float((a.float() - b.float()).pow(2).sum()) for a, b in zip(tp, sp))
    den = sum(float(b.float().pow(2).sum()) for b in sp)
    return math.sqrt(num / den) if den > 0 else float("nan")


# --------------------------------------------------------------------------
# The plugin
# --------------------------------------------------------------------------


class TJEPA(ObjectivePlugin):
    """T-JEPA-MAE (module docstring).

    The constructor's keyword arguments are the YAML's ``plugin_kwargs``.
    """

    def __init__(self, cfg: Any, arch: dict, encoder: nn.Module, *, beta_T: float, sigreg_lambda: float,
                 beta_G: float = 0.1, lambda_r: float = 1.0, ema_start: float = 0.999, ema_end: float = 1.0,
                 ema_schedule: str = "cosine", pred_dim: int = 384, pred_depth: int = 4, pred_heads: int = 6,
                 proj_hidden: int = 2048, proj_dim: int = 128, sigreg_slices: int = 1024, sigreg_knots: int = 17,
                 sigreg_tmax: float = 3.0) -> None:
        super().__init__(cfg, arch, encoder)
        if int(getattr(encoder, "num_leads", 1)) != 1:
            raise ValueError("tjepa is a per-lead arm: use encoder_mode per_lead")
        for name, v in (("beta_T", beta_T), ("sigreg_lambda", sigreg_lambda), ("beta_G", beta_G),
                        ("lambda_r", lambda_r)):
            if not (math.isfinite(float(v)) and float(v) >= 0.0):
                raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")
        if not 0.0 <= float(ema_start) <= float(ema_end) <= 1.0:
            raise ValueError(f"need 0 <= ema_start <= ema_end <= 1, got {ema_start}, {ema_end}")
        if ema_schedule not in EMA_SCHEDULES:
            raise ValueError(f"ema_schedule must be one of {EMA_SCHEDULES}, got {ema_schedule!r}")
        if int(sigreg_slices) < 1 or int(sigreg_knots) < 2 or float(sigreg_tmax) <= 0:
            raise ValueError("need sigreg_slices >= 1, sigreg_knots >= 2, sigreg_tmax > 0")
        self.beta_T, self.beta_G = float(beta_T), float(beta_G)
        self.sigreg_lambda, self.lambda_r = float(sigreg_lambda), float(lambda_r)
        self.ema_start, self.ema_end, self.ema_schedule = float(ema_start), float(ema_end), ema_schedule
        self.sigreg_kw = {"n_slices": int(sigreg_slices), "knots": int(sigreg_knots), "t_max": float(sigreg_tmax)}

        d = int(self.arch["embed_dim"])
        n_patches = int(self.arch["seq_len"]) // int(self.arch["patch_size"])
        self.teacher = make_teacher(encoder)
        self.predictor = LatentPredictor(d, n_patches, dim=int(pred_dim), depth=int(pred_depth),
                                         heads=int(pred_heads), mlp_ratio=int(self.arch.get("mlp_ratio", 4)),
                                         out_dim=d)
        self.qhead = nn.Linear(d, d)
        nn.init.zeros_(self.qhead.weight)  # zero-init output (module docstring)
        nn.init.zeros_(self.qhead.bias)
        self.projector = BNProjector(d, int(proj_hidden), int(proj_dim))
        self.register_buffer("ema_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("tau_last", torch.full((), float("nan"), dtype=torch.float32))
        self._diag_ref: dict[str, torch.Tensor] | None = None

    # -- bookkeeping ---------------------------------------------------------

    def train(self, mode: bool = True) -> "TJEPA":
        super().train(mode)
        self.teacher.eval()  # the teacher is never in training mode
        return self

    def state_dict_for_save(self) -> dict[str, Any]:
        """Everything except the teacher, which is an EMA of weights already in ``encoder.pt``."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("teacher.")}

    def tau_at(self, progress: float) -> float:
        """EMA momentum at run ``progress`` in [0, 1]: ``ema_start`` -> ``ema_end``, cosine (BYOL) or linear."""
        p = min(max(float(progress), 0.0), 1.0)
        if self.ema_schedule == "cosine":
            return self.ema_end - (self.ema_end - self.ema_start) * (math.cos(math.pi * p) + 1.0) / 2.0
        return self.ema_start + (self.ema_end - self.ema_start) * p

    # -- objective -------------------------------------------------------------

    def components(self, encoder: nn.Module, x: torch.Tensor, generator: torch.Generator | None,
                   projector: nn.Module | None = None) -> dict[str, torch.Tensor]:
        """Unweighted terms for one batch ``x [B, 12, seq]``.

        Returns ``recon``, ``latent_T``, ``latent_G``, ``sigreg`` (=
        ``sigreg_m + lambda_r * sigreg_r``), ``sigreg_m``, ``sigreg_r`` and
        ``latent_T_cos``. The last is the mean cosine between the predicted
        and target latents at the masked patches; it is logged, not
        optimised.
        """
        enc = encode_per_lead_tokens(encoder, x, self.mask_ratio)  # tokens [B, L, 2 + n_vis, D]
        recon = encoder.forward_loss(x, decode_per_lead_tokens(encoder, enc), enc.mask)
        with torch.no_grad():
            full = encode_per_lead_tokens(self.teacher, x, 0.0).tokens  # [B, L, n + 2, D], full view
        y_hat = self.predictor(enc.tokens, enc.ids_restore)  # [B, L, n, D]
        with torch.autocast(device_type=x.device.type, enabled=False):
            y = F.layer_norm(full.float(), (full.shape[-1],))  # non-affine LN target, no grad
            y_patch = y[:, :, 1:-1]
            m = enc.mask.float()
            n_masked = m.sum().clamp_min(1.0)
            yh = y_hat.float()
            latent_t = ((yh - y_patch).square().mean(-1) * m).sum() / n_masked
            c = enc.tokens[:, :, 0].float()  # masked-view SEP, [B, L, D]
            latent_g = (self.qhead(c) - y[:, :, 0]).square().mean()
            b, n_leads, d = c.shape
            proj = self.projector if projector is None else projector
            p = proj(c.reshape(b * n_leads, d)).reshape(b, n_leads, -1)
            s, s_m, s_r = lc_sigreg(p, generator, self.lambda_r, **self.sigreg_kw)
            with torch.no_grad():
                cos = (F.cosine_similarity(yh.detach(), y_patch, dim=-1) * m).sum() / n_masked
        return {"recon": recon, "latent_T": latent_t, "latent_G": latent_g, "sigreg": s, "sigreg_m": s_m,
                "sigreg_r": s_r, "latent_T_cos": cos}

    def weighted_aux(self, t: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.beta_T * t["latent_T"] + self.beta_G * t["latent_G"] + self.sigreg_lambda * t["sigreg"]

    def step(self, encoder, x, beta, generator, *, rows=None, targets=None, progress=0.0):
        t = self.components(encoder, x, generator)
        aux = self.weighted_aux(t)
        loss = t["recon"] + aux
        names = list(t) + ["align", "loss"]
        vals = torch.stack([v.detach().float() for v in t.values()] + [aux.detach().float(), loss.detach().float()])
        comps = dict(zip(names, vals.cpu().tolist()))  # one device sync
        if not all(math.isfinite(v) for v in comps.values()):
            raise FloatingPointError(f"tjepa: non-finite loss component(s) {comps}")
        comps.pop("loss")
        comps["tau"] = self.tau_at(progress)  # the momentum after_optimizer_step applies after this step
        return loss, comps

    @torch.no_grad()
    def after_optimizer_step(self, encoder, *, step, progress):
        tau = self.tau_at(progress)
        ema_update(self.teacher, encoder, tau)
        self.ema_updates += 1
        self.tau_last.fill_(tau)

    # -- diagnostics -------------------------------------------------------------

    @torch.no_grad()
    def diagnostics(self, encoder: nn.Module, x: torch.Tensor) -> dict[str, Any]:
        from src.objectives.pretrain import centred_geometry  # lazy: pretrain imports the plugin module

        was_training = encoder.training
        encoder.eval()
        devices = [x.device] if x.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(DIAG_SEED)  # the same patch mask at init and final
            gen = torch.Generator().manual_seed(DIAG_SEED)
            # BN on batch statistics without touching the running ones: a throw-away copy
            t = self.components(encoder, x, gen, projector=copy.deepcopy(self.projector).train())
        vals = {k: float(v) for k, v in t.items()}
        recon = vals["recon"]
        weighted = {"latent_T": self.beta_T * vals["latent_T"], "latent_G": self.beta_G * vals["latent_G"],
                    "sigreg": self.sigreg_lambda * vals["sigreg"]}
        s_sep = encode_per_lead_tokens(encoder, x, 0.0).tokens[:, :, 0].float()  # [B, L, D]
        t_sep = encode_per_lead_tokens(self.teacher, x, 0.0).tokens[:, :, 0].float()
        d = s_sep.shape[-1]
        agree = F.cosine_similarity(F.layer_norm(s_sep, (d,)), F.layer_norm(t_sep, (d,)), dim=-1).mean()
        z = s_sep.reshape(-1, d)
        z = ((z - z.mean(0)) / z.std(0).clamp_min(1e-6)).reshape(s_sep.shape)
        lc_full, lc_full_m, lc_full_r = lc_sigreg(z, torch.Generator().manual_seed(DIAG_SEED), 1.0, n_slices=256,
                                                  knots=self.sigreg_kw["knots"], t_max=self.sigreg_kw["t_max"])
        out: dict[str, Any] = {
            "weights": {"beta_T": self.beta_T, "beta_G": self.beta_G, "sigreg_lambda": self.sigreg_lambda,
                        "lambda_r": self.lambda_r},
            "ema_updates": int(self.ema_updates),
            "tau_last": float(self.tau_last),
            "diag_batch": vals,
            "weighted": weighted,
            "weighted_over_recon": {k: (v / recon if recon > 0 else float("nan")) for k, v in weighted.items()},
            "teacher_student_param_rel_dist": teacher_student_distance(self.teacher, encoder),
            "fullview_sep_cos_student_teacher": float(agree),
            "teacher_geometry_cls": centred_geometry(t_sep),
            "lc_sigreg_fullview_sep_standardised": {"total": float(lc_full), "m": float(lc_full_m),
                                                    "r": float(lc_full_r), "n_slices": 256},
        }
        if self._diag_ref is None:
            self._diag_ref = {"student": s_sep.cpu(), "teacher": t_sep.cpu()}
        else:
            drift = {}
            for name, now in (("student", s_sep), ("teacher", t_sep)):
                ref = self._diag_ref[name].to(now.device)
                drift[f"{name}_sep_cos_to_init"] = float(F.cosine_similarity(now, ref, dim=-1).mean())
                drift[f"{name}_sep_rel_change"] = float((now - ref).norm() / ref.norm().clamp_min(1e-12))
            out["drift_from_init"] = drift
        if was_training:
            encoder.train()
        return out


__all__ = ["TJEPA", "LatentPredictor", "BNProjector", "make_teacher", "ema_update", "epps_pulley", "sigreg",
           "lc_sigreg", "teacher_student_distance"]
