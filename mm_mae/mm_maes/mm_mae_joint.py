import torch
import torch.nn as nn
from mm_maes.mm_mae import MMMAE


class MMaggMAE(MMMAE):
    def __init__(
        self,
        encoders,
        decoders,
        evaluator,
        modality_names,
        learning_rate,
        learning_rate_weight_decay,
        batch_size,
        num_nodes,
        num_gpus,
        num_samples_lr_train,
        n_epochs,
        n_epochs_warmup,
        offline_eval,
        patch_size,
        mask_ratio,
        regularization_tokens,
        use_latent_heads,
        annealingmodule,
    ):
        super().__init__(
            encoders,
            decoders,
            evaluator,
            modality_names,
            learning_rate,
            learning_rate_weight_decay,
            batch_size,
            num_nodes,
            num_gpus,
            num_samples_lr_train,
            n_epochs,
            n_epochs_warmup,
            offline_eval,
        )
        self.emb_dim = encoders[0].emb_dim
        self.img_size = encoders[0].image_size
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.regularization_tokens = regularization_tokens
        self.use_latent_heads = use_latent_heads
        if self.use_latent_heads:
            self.latent_heads = nn.ModuleDict(
                {
                    mod_name: nn.Linear(self.emb_dim, self.emb_dim)
                    for mod_name in self.modality_names
                }
            )
        self.save_hyperparameters()

    def forward(self, batch):
        data = batch[0]
        # encode views
        enc_out = {}
        # decode views
        masks = {}
        mods_rec = {}
        feats = []
        latent_heads_out = {}
        for m, key in enumerate(self.modality_names):
            # encode
            mod_m = data[key]
            self.encoders[m].set_mask_ratio(self.mask_ratio)
            feat_m, backward_indices_m = self.encoders[m](mod_m)
            if self.regularization_tokens == "cls":
                # use only CLS token
                lat_m = feat_m.movedim(0, 1)[:, 0, :]
                # use all tokens
            else:
                lat_m = torch.flatten(feat_m.movedim(0, 1), start_dim=1)
            if self.use_latent_heads:
                if self.training or self.regularize_cls_token:
                    lat_out_m = self.latent_heads[key](lat_m)
                else:
                    lat_out_m = lat_m
            else:
                lat_out_m = lat_m
            latent_heads_out[key] = lat_out_m
            feats.append(lat_out_m.unsqueeze(0))
            enc_out[key] = [feat_m, backward_indices_m]
        feats_avg = torch.cat(feats, dim=0).mean(dim=0)
        enc_out["joint"] = feats_avg

        # decode
        for m, key in enumerate(self.modality_names):
            feat_m, backward_indices_m = enc_out[key]
            if self.regularize_cls_token:
                feat_m_out = torch.cat(
                    [feats_avg.unsqueeze(0), feat_m[1:, :, :]], dim=0
                )
            else:
                # use all tokens
                if self.use_latent_heads:
                    feat_m_out = feats_avg.reshape_as(feat_m)
                else:
                    feat_m_out = feats_avg.reshape_as(feat_m)
            pred_m, mask_m = self.decoders[m](feat_m_out, backward_indices_m)
            mods_rec[key] = pred_m
            masks[key] = mask_m
        return (mods_rec, masks, enc_out, latent_heads_out)

    def compute_loss(
        self, str_set, mods, preds, masks, cls_mse, cls_cosine, cls_simclr
    ):
        losses = []
        for key in self.modality_names:
            mod_m = mods[key]
            pred_m = preds[key]
            mask_m = masks[key]
            loss_m = torch.mean((pred_m - mod_m) ** 2 * mask_m) / self.mask_ratio
            losses.append(loss_m.unsqueeze(dim=0))
            self.log(f"{str_set}/loss/rec_loss_{key}", loss_m, sync_dist=True)
        loss_avg = torch.cat(losses).mean()
        self.log(str_set + "/loss/loss", loss_avg, sync_dist=True)
        return loss_avg
