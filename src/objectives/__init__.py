"""S4.1 -- the inter-lead objective study.

The anchor's pretraining pulls the twelve per-lead embeddings of one ECG
together with an MSE alignment term. The paper's spine is the question of
whether that term erases the inter-lead *contrast* (RBBB is what V1 does that
V6 does not) which the downstream head then has to read back out of the same
embeddings. This package is a plain-PyTorch pretraining runner that holds the
backbone (ViT-B, patch 50), the data and the head fixed and varies only the
objective, so that a difference in the downstream battery can be attributed to
the objective and nothing else (S4.1a).

Modules::

    data      memmap signal cache -> leads-first tensors, fold-excluded sampler
    model     build the ST_MEM encoder in per-lead (anchor) or joint mode
    losses    the alignment terms: none, mse, cosine, contrastive, barlow, projector
    masking   patch masking (anchor) and cross-lead predictive masking
    pretrain  config, training loop, checkpoint, representation diagnostics, CLI

Nothing here computes a downstream metric; that is src/eval/metrics.py's job.
"""
