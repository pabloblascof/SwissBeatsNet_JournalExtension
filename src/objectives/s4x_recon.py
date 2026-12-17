"""S4X reconstruction arms ``tcmae`` and ``normpix`` (DECISIONS.md D-033, ``docs/journal/S4X_DESIGN.md``).

Both arms keep the anchor exactly as it is -- per-lead ``ST_MEM`` encoder,
``good_disco`` start, the D-019 recipe, the same input cache -- and change one
thing in the reconstruction. Both run through the plugin hook
(:mod:`src.objectives.plugins`); only ``encoder.pt`` is used downstream.

``tcmae`` -- :class:`TerritoryConditionalMAE`, research note R4 section 5.2 (Arm E)
    Lead ``l``'s decoder receives a context vector built from the SEP tokens of
    the *other* leads in its anatomical territory, added to every decoder token
    after the positional embedding::

        c_l   = W_c . mean_{j in T(l), j != l} SEP_j        (W_c zero-initialised)
        dec_l = Decoder(tokens_l + delta_l * c_l),   delta_l ~ Bernoulli(1 - ctx_drop)
        loss  = the anchor's masked-patch MSE (ST_MEM.forward_loss)

    The decoder can take territory-shared content from ``c_l``, so lead ``l``'s
    own tokens are driven towards what its neighbours cannot supply, while the
    neighbours' SEP tokens (the tokens the head reads) are trained *by
    reconstruction* to carry territory-shared waveform content. No record-level
    contrast; the encoder stays per-lead and is untouched, so nothing changes at
    inference. ``SEP_j`` is token 0 (the left SEP the head reads), as in R4's
    sketch. Territories are R4's: inferior II/III/aVF, lateral I/aVL/V5/V6,
    septal V1/V2, anterior V3/V4; aVR has no territory and gets the
    leave-one-out mean of all other leads (R4's sketch default,
    ``avr_context: global``) or no context (``none``).

    Gate (R4): ``W_c`` (weight and bias) starts at zero, so step 0 is exactly
    the anchor MAE; R4 specifies no further ramp, so ``ctx_warmup`` is 0.0 in
    the arm's YAML (a positive value would scale the context linearly from 0 to
    1 over that fraction of training). Context dropout ``ctx_drop`` = 0.5 per
    (record, lead) keeps the unconditioned per-lead path sufficient. The
    dropout draw uses the runner's CPU generator, never the global RNG, so the
    patch masks are the same stream the ``none`` control draws.

    The masking is the anchor's (independent per lead, ratio 0.9) -- not R4's
    padding-aware variant, which R4 pairs with its own ``none_pad`` control;
    the S4X control is ``none`` (S4X_DESIGN.md section 2).

``normpix`` -- :class:`NormPixMAE`, research note R5 Arm 2 without the band change
    The ST-MEM/MAE reference target: every 50-sample patch is normalised by its
    own mean and variance before the masked MSE, with a variance floor
    (``(var + var_floor) ** 0.5``, ``var_floor`` = 1e-2 per R5) because 200 ms
    isoelectric patches have near-zero variance after the per-lead z-score, and
    the reference mask ratio 0.75 (the YAML's ``mask_ratio``, which the plugin
    base class reads). The variance is the unbiased one, as in
    ``ST_MEM.forward_loss`` (``norm_pix_loss``); with ``var_floor`` 1e-6 the two
    losses are identical. Input cache and preprocessing are unchanged.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from src.objectives.model import EncodedLeads, decode_per_lead_tokens, encode_per_lead_tokens
from src.objectives.plugins import ObjectivePlugin

#: Lead order of the signal cache (Challenge WFDB order; ``src.compass.representation.LEAD_NAMES``).
LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")

#: R4 section 5.2: "I, aVL, V5, V6 -> lateral; II, III, aVF -> inferior; V1, V2 -> septal;
#: V3, V4 -> anterior; aVR -> none."
TERRITORIES: dict[str, tuple[str, ...]] = {
    "inferior": ("II", "III", "aVF"),
    "lateral": ("I", "aVL", "V5", "V6"),
    "septal": ("V1", "V2"),
    "anterior": ("V3", "V4"),
}
AVR_CONTEXT = ("global", "none")


def territory_matrix(avr_context: str = "global") -> torch.Tensor:
    """``[12, 12]`` averaging weights ``A`` with ``ctx_l = sum_j A[l, j] SEP_j``.

    Row ``l`` is the leave-one-out mean over ``l``'s territory (zero diagonal,
    rows sum to one); the aVR row is the leave-one-out mean over the other 11
    leads (``global``) or all zeros (``none``).
    """
    if avr_context not in AVR_CONTEXT:
        raise ValueError(f"avr_context must be one of {AVR_CONTEXT}, got {avr_context!r}")
    n = len(LEAD_NAMES)
    a = torch.zeros(n, n)
    covered: set[str] = set()
    for leads in TERRITORIES.values():
        idx = [LEAD_NAMES.index(name) for name in leads]
        for i in idx:
            for j in idx:
                if i != j:
                    a[i, j] = 1.0 / (len(idx) - 1)
        covered.update(leads)
    if covered != set(LEAD_NAMES) - {"aVR"}:
        raise AssertionError("every lead but aVR must belong to exactly one territory")
    avr = LEAD_NAMES.index("aVR")
    if avr_context == "global":
        a[avr] = 1.0 / (n - 1)
        a[avr, avr] = 0.0
    return a


def territory_context(sep: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``sep [B, 12, D]`` (one summary token per lead) -> ``[B, 12, D]`` neighbour means."""
    return torch.einsum("lj,bjd->bld", weights.to(sep.dtype), sep)


def decode_with_context(encoder: nn.Module, enc: EncodedLeads, ctx_dec: torch.Tensor) -> torch.Tensor:
    """``ST_MEM.forward_decoder`` for per-lead tokens, line for line, plus a
    per-(record, lead) vector added to every decoder token (SEP, visible and
    mask tokens) after the positional embedding.

    ``enc.tokens [B, 12, T, D]``, ``ctx_dec [B, 12, D_dec]``; returns predicted
    patches ``[B, 12, n_patches, patch_size]``. With ``ctx_dec = 0`` this is
    :func:`src.objectives.model.decode_per_lead_tokens` exactly.
    """
    if encoder.num_leads != 1:
        raise ValueError("decode_with_context needs the per-lead encoder (num_leads == 1)")
    b, c, t, _ = enc.tokens.shape
    x = encoder.to_decoder_embedding(rearrange(enc.tokens, "b c n p -> (b c) n p"))[:, None]  # [N, 1, T, Dd]
    ids = rearrange(enc.ids_restore, "b c n -> (b c) 1 n")
    n_all, dd = ids.shape[2], x.shape[-1]
    mask_tok = encoder.mask_embedding.unsqueeze(1).repeat(x.shape[0], 1, n_all + 2 - t, 1)
    x_wo = torch.cat([x[:, :, 1:-1, :], mask_tok], dim=2)
    x_wo = torch.gather(x_wo, dim=2, index=ids.unsqueeze(-1).repeat(1, 1, 1, dd))
    x_wo = x_wo + encoder.decoder_pos_embed[:, 1:n_all + 1, :].unsqueeze(1)
    left = x[:, :, :1, :] + encoder.decoder_pos_embed[:, :1, :].unsqueeze(1)
    right = x[:, :, -1:, :] + encoder.decoder_pos_embed[:, -1:, :].unsqueeze(1)
    h = torch.cat([left, x_wo, right], dim=2)[:, 0]  # [N, n_all + 2, Dd]
    h = h + rearrange(ctx_dec, "b c e -> (b c) e")[:, None, :]
    for block in encoder.decoder_blocks:
        h = block(h)
    pred = encoder.decoder_head(encoder.decoder_norm(h))[:, 1:-1, :]
    return rearrange(pred, "(b c) n p -> b c n p", b=b, c=c)


def normalised_patch_target(x: torch.Tensor, patch_size: int, var_floor: float) -> torch.Tensor:
    """``x [B, 12, L]`` -> per-patch normalised target ``[B, 12, L / patch_size, patch_size]``:
    ``(patch - mean) / (var + var_floor) ** 0.5`` with the unbiased variance, in float32."""
    target = rearrange(x.float(), "b c (n p) -> b c n p", p=patch_size)
    mean = target.mean(dim=-1, keepdim=True)
    var = target.var(dim=-1, keepdim=True)
    return (target - mean) / (var + var_floor) ** 0.5


def masked_patch_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over masked patches of the per-patch MSE (``ST_MEM.forward_loss``'s reduction)."""
    per_patch = ((pred.float() - target.float()) ** 2).mean(dim=-1)
    mask = mask.to(per_patch.dtype)
    return (per_patch * mask).sum() / mask.sum()


def _check_per_lead(cfg: Any, encoder: nn.Module, name: str) -> None:
    if getattr(cfg, "encoder_mode", "per_lead") != "per_lead" or encoder.num_leads != 1:
        raise ValueError(f"{name} keeps the anchor's per-lead encoder (encoder_mode: per_lead)")


class TerritoryConditionalMAE(ObjectivePlugin):
    """``tcmae``: territory-conditional masked reconstruction (R4 Arm E). See the module docstring."""

    def __init__(self, cfg: Any, arch: dict, encoder: nn.Module, *, ctx_drop: float = 0.5,
                 ctx_warmup: float = 0.0, avr_context: str = "global") -> None:
        super().__init__(cfg, arch, encoder)
        _check_per_lead(cfg, encoder, "tcmae")
        if not 0.0 <= float(ctx_drop) < 1.0:
            raise ValueError(f"ctx_drop must be in [0, 1), got {ctx_drop}")
        if not 0.0 <= float(ctx_warmup) <= 1.0:
            raise ValueError(f"ctx_warmup is a fraction of training in [0, 1], got {ctx_warmup}")
        self.ctx_drop = float(ctx_drop)
        self.ctx_warmup = float(ctx_warmup)
        self.avr_context = avr_context
        self.seed = int(getattr(cfg, "seed", 0))
        self.register_buffer("territory", territory_matrix(avr_context), persistent=False)
        # W_c: embed_dim -> decoder width. Created as zeros (not nn.Linear + zero_): no draw from
        # the global RNG, so the mask stream matches the none control's from the first step.
        self.ctx_weight = nn.Parameter(torch.zeros(arch["decoder_embed_dim"], arch["embed_dim"]))
        self.ctx_bias = nn.Parameter(torch.zeros(arch["decoder_embed_dim"]))

    def context(self, tokens: torch.Tensor) -> torch.Tensor:
        """``tokens [B, 12, T, D]`` -> ``c [B, 12, D_dec]`` from the neighbours' token-0 SEP."""
        return F.linear(territory_context(tokens[:, :, 0, :], self.territory), self.ctx_weight, self.ctx_bias)

    def ctx_scale(self, progress: float) -> float:
        return 1.0 if self.ctx_warmup <= 0.0 else min(1.0, float(progress) / self.ctx_warmup)

    def step(self, encoder, x, beta, generator, *, rows=None, targets=None, progress=0.0):
        enc = encode_per_lead_tokens(encoder, x, self.mask_ratio)  # anchor masking: the global RNG, as `none`
        ctx = self.context(enc.tokens)
        keep = (torch.rand(ctx.shape[:2], generator=generator) >= self.ctx_drop).to(ctx.device, ctx.dtype)
        gated = ctx * (keep * self.ctx_scale(progress))[..., None]
        pred = decode_with_context(encoder, enc, gated)
        loss = encoder.forward_loss(x, pred, enc.mask)  # the anchor's masked-patch MSE
        with torch.no_grad():
            ctx_rms = ctx.float().pow(2).mean().sqrt()
        return loss, {"recon": float(loss.detach()), "align": 0.0, "ctx_keep": float(keep.mean()),
                      "ctx_rms": float(ctx_rms)}

    @torch.no_grad()
    def diagnostics(self, encoder: nn.Module, x: torch.Tensor) -> dict[str, Any]:
        """Masked MSE on the diagnostic batch with every lead's context on vs off,
        at one fixed mask draw (the same at init and final; the training RNG
        stream is forked and restored). ``ctx_gain`` = off - on: how much the
        decoder uses the territory context (exactly 0 at init)."""
        was_training = encoder.training
        encoder.eval()
        devices = [x.device] if x.device.type == "cuda" else []
        on = off = n = 0.0
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            for i in range(0, x.shape[0], 50):
                xb = x[i:i + 50]
                enc = encode_per_lead_tokens(encoder, xb, self.mask_ratio)
                ctx = self.context(enc.tokens)
                w = float(xb.shape[0])
                on += w * float(encoder.forward_loss(xb, decode_with_context(encoder, enc, ctx), enc.mask))
                off += w * float(encoder.forward_loss(xb, decode_per_lead_tokens(encoder, enc), enc.mask))
                n += w
        if was_training:
            encoder.train()
        return {"recon_ctx_on": on / n, "recon_ctx_off": off / n, "ctx_gain": (off - on) / n,
                "ctx_weight_fro": float(self.ctx_weight.norm()), "ctx_bias_norm": float(self.ctx_bias.norm()),
                "ctx_drop": self.ctx_drop, "ctx_warmup": self.ctx_warmup, "avr_context": self.avr_context}


class NormPixMAE(ObjectivePlugin):
    """``normpix``: the anchor MAE with ST-MEM's per-patch normalised target and a
    variance floor, at the YAML's ``mask_ratio`` (0.75 for the arm). See the module docstring."""

    def __init__(self, cfg: Any, arch: dict, encoder: nn.Module, *, var_floor: float = 1e-2) -> None:
        super().__init__(cfg, arch, encoder)
        _check_per_lead(cfg, encoder, "normpix")
        if not float(var_floor) > 0.0:
            raise ValueError(f"var_floor must be > 0, got {var_floor}")
        self.var_floor = float(var_floor)
        self.patch_size = int(arch["patch_size"])
        self.seed = int(getattr(cfg, "seed", 0))

    def loss(self, encoder: nn.Module, x: torch.Tensor) -> torch.Tensor:
        enc = encode_per_lead_tokens(encoder, x, self.mask_ratio)
        pred = decode_per_lead_tokens(encoder, enc)
        return masked_patch_mse(pred, normalised_patch_target(x, self.patch_size, self.var_floor), enc.mask)

    def step(self, encoder, x, beta, generator, *, rows=None, targets=None, progress=0.0):
        loss = self.loss(encoder, x)
        return loss, {"recon": float(loss.detach()), "align": 0.0}

    @torch.no_grad()
    def diagnostics(self, encoder: nn.Module, x: torch.Tensor) -> dict[str, Any]:
        """The normalised-target masked MSE on the diagnostic batch at one fixed
        mask draw, and the share of patches whose variance is below the floor
        (where the floor, not the patch's own spread, sets the scale)."""
        was_training = encoder.training
        encoder.eval()
        devices = [x.device] if x.device.type == "cuda" else []
        total = n = 0.0
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            for i in range(0, x.shape[0], 50):
                xb = x[i:i + 50]
                total += float(xb.shape[0]) * float(self.loss(encoder, xb))
                n += float(xb.shape[0])
        if was_training:
            encoder.train()
        var = rearrange(x.float(), "b c (n p) -> b c n p", p=self.patch_size).var(dim=-1)
        return {"normpix_loss": total / n, "frac_patches_var_below_floor": float((var < self.var_floor).float().mean()),
                "var_floor": self.var_floor, "mask_ratio": self.mask_ratio}


__all__ = [
    "LEAD_NAMES", "TERRITORIES", "territory_matrix", "territory_context", "decode_with_context",
    "normalised_patch_target", "masked_patch_mse", "TerritoryConditionalMAE", "NormPixMAE",
]
