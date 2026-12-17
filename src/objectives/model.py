"""Build the ST_MEM encoder in the anchor's (per-lead) or a joint configuration.

Two modes, one architecture, so that the objective sweep never changes the
backbone (S4.1a):

``per_lead``
    Exactly the anchor. One ``ST_MEM`` built with ``num_leads=1`` and applied to
    each of the twelve leads independently: the input ``[B, 12, 2250]`` is
    reshaped to ``[B*12, 1, 2250]``. Leads never attend to one another inside
    the encoder; the only inter-lead coupling is whatever the objective adds
    (HANDOFF.md section 2, D-009). This is the "before" of the study.

``joint``
    The same ``ST_MEM`` built with ``num_leads=12``. The twelve leads' tokens
    form one sequence and attend to each other; each lead gets its own learned
    ``lead_embeddings[i]``. When initialised from ``good_disco`` every weight
    is copied verbatim and the single anchor lead embedding is replicated
    twelve times plus small Gaussian noise (std 0.02, the same scale ST-MEM
    uses to initialise them), so at step 0 the joint encoder computes the same
    per-token features as the anchor except that attention now spans leads.
    This mode is required by ``cross_lead_predictive`` (masking.py), where the
    visible leads must be able to inform the reconstruction of the masked ones.

``encode_per_lead_tokens`` returns tokens in a common ``[B, 12, T, D]`` layout
in both modes so that the losses and the diagnostics are mode-agnostic.

The shipped checkpoint is a Lightning ``MMVMMAE`` state_dict whose twelve
``encoders.m{i}.*`` entries are byte-identical copies (``share_weights: True``).
:func:`load_good_disco_state_dict` takes ``m0`` and strips the prefix. If
``src.models.anchor`` (S0.1) exists its loader and checksum are used instead;
this module never re-implements the sha256 pin.
"""

from __future__ import annotations

import io
import sys
import warnings
from pathlib import Path
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
from einops import rearrange

REPO_ROOT = Path(__file__).resolve().parents[2]
MM_MAE_DIR = REPO_ROOT / "mm_mae"
GOOD_DISCO_DIR = MM_MAE_DIR / "pretrained_enc" / "good_disco"
LIGHTNING_PREFIX = "encoders.m0."

EncoderMode = Literal["per_lead", "joint"]
InitMode = Literal["good_disco", "scratch", "random"]

#: The anchor's architecture (mm_mae/main_mm_mae_stripped.py::init_model with
#: mm_mae/config/chagas.yaml + vit_base_{encoder,decoder}_module). ``num_leads``
#: is set by the mode.
ANCHOR_ARCH: dict = {
    "seq_len": 2250,
    "patch_size": 50,
    "embed_dim": 768,
    "depth": 12,
    "num_heads": 12,
    "decoder_embed_dim": 768,
    "decoder_depth": 4,
    "decoder_num_heads": 12,
    "mlp_ratio": 4,
}

#: A CPU-sized ST_MEM for unit tests. Same sequence and patch geometry as the
#: anchor (45 patches + 2 SEP = 47 tokens), tiny width.
TINY_ARCH: dict = {
    "seq_len": 2250,
    "patch_size": 50,
    "embed_dim": 32,
    "depth": 1,
    "num_heads": 2,
    "decoder_embed_dim": 32,
    "decoder_depth": 1,
    "decoder_num_heads": 2,
    "mlp_ratio": 2,
}


def ensure_mm_mae_on_path() -> None:
    """``mm_mae/networks`` imports as the top-level ``networks`` package; the
    anchor gets that by appending ``mm_mae/`` to ``sys.path`` (team/utils.py).
    We do the same, once, without importing team.utils (which drags in hydra,
    matplotlib and a global config cache)."""
    p = str(MM_MAE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def import_st_mem():
    ensure_mm_mae_on_path()
    from networks.st_mem import ST_MEM  # noqa: WPS433 -- anchor code, path-dependent

    return ST_MEM


def num_leads_for(mode: EncoderMode) -> int:
    if mode == "per_lead":
        return 1
    if mode == "joint":
        return 12
    raise ValueError(f"unknown encoder mode {mode!r}")


def build_st_mem(arch: dict, num_leads: int) -> nn.Module:
    """Instantiate ``ST_MEM`` from an ``arch`` dict (no ``num_leads`` key)."""
    ST_MEM = import_st_mem()
    kw = {k: v for k, v in arch.items() if k != "num_leads"}
    return ST_MEM(num_leads=num_leads, **kw)


# --------------------------------------------------------------------------
# good_disco loading
# --------------------------------------------------------------------------


def _load_split_pth(directory: Path) -> dict:
    """Byte-concatenate the chunked checkpoint and ``torch.load`` it.

    Mirrors ``team.utils.load_split_pth``. The pickle references ``networks.*``
    classes through ``hyper_parameters`` so the anchor path must be importable
    and ``weights_only`` cannot be used.
    """
    ensure_mm_mae_on_path()
    files = sorted(p for p in Path(directory).iterdir() if p.is_file())
    if not files:
        raise FileNotFoundError(f"no checkpoint chunks in {directory}")
    buf = io.BytesIO()
    for p in files:
        buf.write(p.read_bytes())
    buf.seek(0)
    return torch.load(buf, map_location="cpu", weights_only=False)


def strip_lightning_prefix(state_dict: dict, prefix: str = LIGHTNING_PREFIX) -> dict:
    """``encoders.m0.<key>`` -> ``<key>``; every other modality copy is dropped."""
    out = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    if not out:
        raise KeyError(f"no keys with prefix {prefix!r} in checkpoint")
    return out


def load_good_disco_state_dict(directory: Path | str = GOOD_DISCO_DIR) -> dict:
    """The anchor encoder's plain ``ST_MEM`` state_dict (``num_leads=1``).

    Prefers ``src.models.anchor.load_anchor_encoder`` when S0.1 has landed it,
    because that is where the checksum against ``data/manifests/good_disco.json``
    lives. Until then the chunks are read directly and a warning says the pin
    was not checked.
    """
    try:
        from src.models.anchor import load_anchor_encoder  # type: ignore

        enc = load_anchor_encoder()
        return {k: v.detach().cpu() for k, v in enc.state_dict().items()}
    except ImportError:
        pass
    warnings.warn(
        "src.models.anchor not available: loading good_disco without the sha256 "
        "pin (D-013). Fine for pretraining runs; S0.1 must land the manifest.",
        stacklevel=2,
    )
    ckpt = _load_split_pth(Path(directory))
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    return strip_lightning_prefix(sd)


def expand_lead_embeddings(
    state_dict: dict, num_leads: int, noise_std: float, generator: torch.Generator
) -> dict:
    """Replicate ``encoder.lead_embeddings.0`` to ``num_leads`` entries + noise.

    The anchor has one lead embedding; a joint encoder needs twelve distinct
    ones or every lead is indistinguishable to the attention. Noise std 0.02 is
    ST-MEM's own initialisation scale for these vectors, so the perturbation is
    "one init draw" in size, not a re-initialisation.
    """
    sd = dict(state_dict)
    base = sd.pop("encoder.lead_embeddings.0")
    for i in range(num_leads):
        noise = torch.randn(base.shape, generator=generator) * noise_std
        sd[f"encoder.lead_embeddings.{i}"] = base + noise
    return sd


def build_encoder(
    mode: EncoderMode = "per_lead",
    init: InitMode = "good_disco",
    *,
    arch: dict | None = None,
    seed: int = 0,
    lead_embed_noise: float = 0.02,
    good_disco_dir: Path | str = GOOD_DISCO_DIR,
    state_dict: dict | None = None,
) -> nn.Module:
    """Construct the encoder for ``mode`` and initialise it per ``init``.

    ``state_dict`` lets a test inject a ``num_leads=1`` state in place of the
    real checkpoint (same code path, tiny arch). ``arch`` defaults to the
    anchor's ViT-B.
    """
    arch = dict(ANCHOR_ARCH if arch is None else arch)
    num_leads = num_leads_for(mode)
    torch.manual_seed(seed)
    model = build_st_mem(arch, num_leads)
    model.arch = arch  # type: ignore[attr-defined]
    model.mode = mode  # type: ignore[attr-defined]
    if init in ("scratch", "random"):  # ST-MEM's own initialisation (xavier / N(0, 0.02)); D-048 calls it random
        return model
    if init != "good_disco":
        raise ValueError(f"unknown init {init!r}")
    sd = state_dict if state_dict is not None else load_good_disco_state_dict(good_disco_dir)
    if num_leads > 1:
        g = torch.Generator().manual_seed(seed)
        sd = expand_lead_embeddings(sd, num_leads, lead_embed_noise, g)
    model.load_state_dict(sd, strict=True)
    return model


# --------------------------------------------------------------------------
# Encoding / decoding in a common layout
# --------------------------------------------------------------------------


class EncodedLeads(NamedTuple):
    """Encoder output in the common ``[B, 12, T, D]`` layout.

    ``tokens``: ``T = n_visible + 2`` (SEP + visible patches + SEP); 47 at
    ``mask_ratio=0``. ``mask``: ``[B, 12, n_patches]`` 1 = removed.
    ``ids_restore``: ``[B, 12, n_patches]`` the unshuffle index ST_MEM's
    decoder needs.
    """

    tokens: torch.Tensor
    mask: torch.Tensor
    ids_restore: torch.Tensor


def encode_per_lead_tokens(encoder: nn.Module, x: torch.Tensor, mask_ratio: float = 0.0) -> EncodedLeads:
    """Run ``forward_encoder`` and return per-lead tokens ``[B, 12, T, D]``.

    ``x`` is ``[B, 12, 2250]`` (leads-first). In ``per_lead`` mode the leads
    are folded into the batch, in ``joint`` mode they share one sequence and
    are unfolded afterwards with ``'b (c n) p -> b c n p'``.
    """
    b, c, _ = x.shape
    if encoder.num_leads == 1:
        lat, mask, ids = encoder.forward_encoder(x.reshape(b * c, 1, -1), mask_ratio)
        tokens = rearrange(lat, "(b c) n p -> b c n p", b=b, c=c)
        mask = rearrange(mask, "(b c) o n -> b (c o) n", b=b, c=c)
        ids = rearrange(ids, "(b c) o n -> b (c o) n", b=b, c=c)
        return EncodedLeads(tokens, mask, ids)
    if encoder.num_leads != c:
        raise ValueError(f"encoder has {encoder.num_leads} lead embeddings, input has {c} leads")
    lat, mask, ids = encoder.forward_encoder(x, mask_ratio)
    tokens = rearrange(lat, "b (c n) p -> b c n p", c=c)
    return EncodedLeads(tokens, mask, ids)


def decode_per_lead_tokens(encoder: nn.Module, enc: EncodedLeads) -> torch.Tensor:
    """Inverse layout of :func:`encode_per_lead_tokens` around ``forward_decoder``.

    Returns predicted patches ``[B, 12, n_patches, patch_size]``.
    """
    b, c, t, d = enc.tokens.shape
    if encoder.num_leads == 1:
        lat = rearrange(enc.tokens, "b c n p -> (b c) n p")
        ids = rearrange(enc.ids_restore, "b c n -> (b c) 1 n")
        pred = encoder.forward_decoder(lat, ids)  # [(b c), 1, n, p]
        return rearrange(pred, "(b c) o n p -> b (c o) n p", b=b, c=c)
    lat = rearrange(enc.tokens, "b c n p -> b (c n) p")
    return encoder.forward_decoder(lat, enc.ids_restore)


def mean_token_embeddings(tokens: torch.Tensor) -> torch.Tensor:
    """``[B, 12, T, D] -> [B, 12, D]``: the anchor's ``regularization_tokens: all``
    (mean over every token the encoder emitted, SEP included)."""
    return tokens.mean(dim=2)


# --------------------------------------------------------------------------
# Checkpoint format consumed by src/data/features.py
# --------------------------------------------------------------------------


def save_encoder(encoder: nn.Module, path: Path | str, **extra) -> Path:
    """Write ``{'arch', 'num_leads', 'mode', 'state_dict', ...extra}``.

    A plain ``ST_MEM`` state_dict plus the constructor kwargs needed to rebuild
    it, so a consumer needs no config file to load the encoder.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": dict(getattr(encoder, "arch", ANCHOR_ARCH)),
        "num_leads": int(encoder.num_leads),
        "mode": getattr(encoder, "mode", "per_lead" if encoder.num_leads == 1 else "joint"),
        "state_dict": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
    }
    payload.update(extra)
    torch.save(payload, path)
    return path


def load_encoder(path: Path | str, map_location="cpu") -> nn.Module:
    """Rebuild an ``ST_MEM`` from a file written by :func:`save_encoder`."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model = build_st_mem(payload["arch"], payload["num_leads"])
    model.load_state_dict(payload["state_dict"], strict=True)
    model.arch = dict(payload["arch"])  # type: ignore[attr-defined]
    model.mode = payload.get("mode")  # type: ignore[attr-defined]
    return model
