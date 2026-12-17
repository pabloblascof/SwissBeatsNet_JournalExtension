"""S4X wave-3 composite arm ``tcmae_sigreg`` (``docs/journal/S4X_DESIGN.md`` section 6, W3-2).

The two mechanisms that passed five-fold confirmation (DECISIONS.md D-051) act on different parts of the
anchor's masked pass, so they can be added without changing either:

* **tcmae** (:class:`src.objectives.s4x_recon.TerritoryConditionalMAE`): lead ``l``'s decoder also
  receives ``W_c . mean_{j in T(l), j != l} SEP_j`` (``W_c`` zero-initialised, context dropout 0.5 per
  (record, lead)); the loss is the anchor's masked-patch MSE. It changes *what information* the per-lead
  tokens must carry.
* **sigreg** (:class:`src.objectives.s4x_lejepa.SIGRegOnly`): ``beta * lam * SIGReg(p)`` with
  ``p = h_phi(SEP)`` of the same masked pass, per-lead placement. It changes the *geometry* of the
  per-lead SEP tokens (no collapse, no common-mode offset), with no invariance term.

Loss::

    L = L_tcmae + beta * lam * SIGReg(h_phi(SEP_masked))

computed from **one** encoder pass: the masked tokens feed both the territory context / decoder and the
SIGReg projector, exactly as each arm uses them on its own (both read the token-0 SEP of
``encode_per_lead_tokens(encoder, x, mask_ratio)``; ``anchor_masked_forward`` is that call plus the plain
decoder). The two halves are the arms' own modules (``self.tc``, ``self.sr``) built with their own
kwargs, so nothing of either arm is reimplemented here; the YAML's ``plugin_kwargs`` is the union of
``configs/s4x/tcmae.yaml``'s and ``configs/s4x/sigreg.yaml``'s and enters ``config_sha`` like any
plugin's.

Step 0. ``W_c`` (weight and bias) starts at zero, so the decoder is the anchor's decoder and the first loss
equals the ``sigreg`` arm's first loss on the same batch and RNG state (and its reconstruction part equals
``tcmae``'s and the anchor MAE's); the encoder's step-0 gradient is ``sigreg``'s. RNG: the patch mask draws
from the global RNG (as every arm); the runner's CPU generator gives first the SIGReg directions (as
``sigreg``) and then the context-dropout draw (as ``tcmae``). Building ``self.tc`` draws nothing, and
``self.sr``'s projector draws from the global RNG exactly as ``SIGRegOnly``'s does, so the mask stream is
the ``sigreg`` arm's.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.objectives.model import encode_per_lead_tokens
from src.objectives.plugins import ObjectivePlugin
from src.objectives.s4x_lejepa import SIGRegOnly
from src.objectives.s4x_recon import TerritoryConditionalMAE, decode_with_context

#: Keyword arguments of each half (the constructor splits ``plugin_kwargs`` by these).
TC_KWARGS = ("ctx_drop", "ctx_warmup", "avr_context")
SR_KWARGS = ("beta", "lam", "placement", "lambda_r", "token", "proj_dim", "proj_hidden", "n_slices", "knots",
             "t_max")


class TerritoryConditionalSIGReg(ObjectivePlugin):
    """W3-2 ``tcmae_sigreg``: ``L_tcmae + beta * lam * SIGReg(p)`` from one masked pass (module docstring)."""

    def __init__(self, cfg: Any, arch: dict, encoder: nn.Module, **kwargs: Any) -> None:
        super().__init__(cfg, arch, encoder)
        unknown = set(kwargs) - set(TC_KWARGS) - set(SR_KWARGS)
        if unknown:
            raise TypeError(f"{type(self).__name__} got unexpected plugin_kwargs {sorted(unknown)}")
        # tcmae first: it draws nothing from the global RNG (W_c is created as zeros).
        self.tc = TerritoryConditionalMAE(cfg, arch, encoder, **{k: kwargs[k] for k in TC_KWARGS if k in kwargs})
        self.sr = SIGRegOnly(cfg, arch, encoder, **{k: kwargs[k] for k in SR_KWARGS if k in kwargs})
        if self.tc.mask_ratio != self.sr.mask_ratio:  # both read cfg.mask_ratio; kept as a guard
            raise AssertionError("the two halves must share the masked pass")

    def step(self, encoder, x, beta, generator, *, rows=None, targets=None, progress=0.0):
        enc = encode_per_lead_tokens(encoder, x, self.mask_ratio)  # anchor masking: the global RNG
        # SIGReg half (directions drawn first from the runner's generator, as in SIGRegOnly.step).
        p, pred, reg, parts = self.sr.terms(self.sr.features(enc.tokens), generator)
        # tcmae half (context dropout drawn next, as in TerritoryConditionalMAE.step).
        ctx = self.tc.context(enc.tokens)
        keep = (torch.rand(ctx.shape[:2], generator=generator) >= self.tc.ctx_drop).to(ctx.device, ctx.dtype)
        gated = ctx * (keep * self.tc.ctx_scale(progress))[..., None]
        recon = encoder.forward_loss(x, decode_with_context(encoder, enc, gated), enc.mask)
        with torch.autocast(device_type=x.device.type, enabled=False):
            align = self.sr.weighted(pred, reg)
            loss = recon.float() + align
        with torch.no_grad():
            pd = p.detach()
            comps = {
                "recon": float(recon.detach()),
                "align": float(align.detach()),
                "pred": float(pred.detach()),
                "sigreg": float(reg.detach()),
                "proj_std": float(pd.std(0).mean()),
                "proj_offset_rms": float(pd.mean(0).square().mean().sqrt()),
                "ctx_keep": float(keep.mean()),
                "ctx_rms": float(ctx.float().pow(2).mean().sqrt()),
            }
            comps.update({k: float(v.detach()) for k, v in parts.items()})
        return loss, comps

    @torch.no_grad()
    def diagnostics(self, encoder: nn.Module, x: torch.Tensor) -> dict[str, Any]:
        """Each half's own diagnostics (both fork the RNG, so the training streams are untouched)."""
        return {"tcmae": self.tc.diagnostics(encoder, x), "sigreg": self.sr.diagnostics(encoder, x)}


__all__ = ["TerritoryConditionalSIGReg", "TC_KWARGS", "SR_KWARGS"]
