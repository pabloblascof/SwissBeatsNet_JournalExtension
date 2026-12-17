import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from mm_maes.mm_mae import MMMAE
from mm_maes.utils import ContrastiveLoss
from utils.generic import (
    get_text_modalities,
    has_text_modality,
    is_text_modality,
    remove_text_modalities_from_list,
    prepare_data,
    transform_outputs
)
from hydra.utils import instantiate

# EDIT
import sys  
sys.path.append("/local/home/user/ecg_chagas/code/")  
sys.path.append("data/ecg_chagas/code/")   
from team.utils_circular import check_tensor


class MMVMMAE(MMMAE):

    def __init__(
        self,
        encoders,
        decoders,
        evaluator,
        annealingmodule,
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
        regularization_metric,
        compute_rec,
        temperature,
        sync_logs_on_epoch_end,
        use_bce_loss,
        log_debug,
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
            sync_logs_on_epoch_end,
        )

        enc_keys = list(encoders.keys())
        if len(get_text_modalities(enc_keys)) == len(enc_keys):
            raise Exception("Text-modality only is not supported")
        else:
            if has_text_modality(enc_keys):
                tm = get_text_modalities(enc_keys)[0]
                self.emb_dim_text = encoders[tm].model.config.hidden_size
                remove_text_modalities_from_list(enc_keys)
                assert self.emb_dim_text == encoders[tm].emb_dim
            assert not has_text_modality(enc_keys)

            # EDIT
            self.emb_dim = encoders[enc_keys[0]].encoder.width
            # PREV
            # self.emb_dim = encoders[enc_keys[0]].emb_dim

            # EDIT (commented this out)
            # self.img_size = encoders[enc_keys[0]].image_size

        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.use_latent_heads = use_latent_heads
        self.regularization_tokens = regularization_tokens
        self.regularization_metric = regularization_metric
        self.compute_rec = compute_rec
        self.temperature = temperature
        self.simclr_loss = ContrastiveLoss(self.temperature)
        self.log_debug = log_debug

        if self.use_latent_heads:
            self.latent_heads = nn.ModuleDict(
                {
                    mod_name: nn.Linear(self.emb_dim, self.emb_dim)
                    for mod_name in self.modality_names
                    if not is_text_modality(mod_name)
                }
            )
            if has_text_modality(modality_names):
                for text_mod_name in get_text_modalities(self.modality_names):
                    self.latent_heads.add_module(
                        text_mod_name, nn.Linear(self.emb_dim_text, self.emb_dim)
                    )

        if self.regularization_metric == "mix":
            self.a = torch.tensor(0.33, requires_grad=False)
            self.b = torch.tensor(0.33, requires_grad=False)
            self.c = torch.tensor(0.33, requires_grad=False)

        self.beta_annealing = annealingmodule
        self.save_hyperparameters()

    def forward(self, data):
        # encode modalities
        enc_out = {}
        latent_heads_out = {}
        # decode modalities
        masks = {}
        mods_rec = {}
        text_losses = {}

        for m, key in enumerate(self.modality_names):

            # encode
            # EDIT (commented following line out)
            # self.encoders[key].set_mask_ratio(self.mask_ratio)

            mod_m = data[key]

            # EDIT (commented the following three lines out)
            # inputs = {}
            # inputs["data"] = mod_m
            # inputs["modality_index"] = m

            # EDIT
            st_mem_enc_out = self.encoders[key].forward_encoder(mod_m, self.mask_ratio) 

            # EDIT
            # even though we will use st_mem_enc_out for decoding we still need to
            # package st_mem_enc_out into the format expected by mm_mae (e.g. for logging)
            e_m_out = transform_outputs(st_mem_enc_out)
            # PREV
            # e_m_out = self.encoders[key](inputs)  # mod_m for text must be a dict
            
            enc_out[key] = e_m_out

            # get encoder decoder outputs
            if not is_text_modality(key):
                # vision modality
                feat_m = e_m_out["features"]
                if self.log_debug:
                    self.log(key + "_bad_patches_ratio", e_m_out["bad_patches_ratio"])
                    self.log(
                        key + "_max_bad_patches_imgs", e_m_out["max_bad_patches_imgs"]
                    )
                if self.regularization_tokens == "cls":
                    # use only CLS token
                    lat_m = feat_m.movedim(0, 1)[:, 0, :]
                elif self.regularization_tokens == "all_but_cls":
                    lat_m = torch.mean(feat_m.movedim(0, 1)[:, 1:, :], dim=1)
                elif self.regularization_tokens == "all":
                    # use all tokens
                    lat_m = torch.mean(feat_m.movedim(0, 1), dim=1)
                else:
                    raise ValueError(
                        "regularization tokens must be in [cls, all, all_but_cls]"
                    )

                inputs = e_m_out
                inputs["modality_index"] = m

                # EDIT
                st_mem_dec_out = self.encoders[key].forward_decoder(st_mem_enc_out[0], st_mem_enc_out[2]) 
                check_tensor(st_mem_dec_out, expected_shape=[None, 1, None, None], finite=True, name="recon")  # [batch_dim, num_leads, num_patches, patch_size]
                dec_m_out = {"img": st_mem_dec_out, "mask": st_mem_enc_out[1]}  # put outputs into format that mm_mae dec would have returned
                # PREV
                # dec_m_out = self.decoders[key](inputs)

                if self.hparams.use_bce_loss:
                    dec_m_out["img"] = torch.sigmoid(dec_m_out["img"])
                mods_rec[key] = dec_m_out["img"]
                masks[key] = dec_m_out["mask"]
            else:
                # text modality
                lat_m = e_m_out["cls_embedding"]
                mods_rec[key] = None
                masks[key] = None
                text_losses[key] = e_m_out["loss"]

            if self.use_latent_heads:
                lat_out_m = self.latent_heads[key](lat_m)
            else:
                lat_out_m = lat_m

            latent_heads_out[key] = lat_out_m

        return mods_rec, masks, enc_out, latent_heads_out, text_losses

    def compute_loss(
        self, str_set, mods, preds, masks, latent_heads_out, mod_masks, text_losses
    ):
        log_dict = {}
        vision_losses = []
        losses = []
        total_loss = torch.zeros((), device=self.device)
        if self.compute_rec:
            for _, key in enumerate(self.modality_names):
                if not is_text_modality(key):
                    # vision modality
                    mod_m = mods[key]
                    pred_m = preds[key]
                    mask_m = masks[key]
                    mod_mask_m = mod_masks[key]

                    # EDIT: st_mem decoder returns reconstructed patches but as far as I can tell the loss function operates on the unpatchified objects i.e. unpatchify
                    # using the repectice method of ST_MEM (since self.encoders is 12 ST_MEM instances we can just retrieve the first instance to call unpatchify on)
                    check_tensor(pred_m, expected_shape=[None, 1, None, None], finite=True, name="recon")  # [batch_dim, num_leads, num_patches, patch_size]
                    pred_m = self.encoders["m0"].unpatchify(pred_m)
                    check_tensor(pred_m, expected_shape=[None, 1, None], finite=True, name="recon")  # [batch_dim, num_leads, seq_len (= num_patches * patch_size)]

                    # EDIT: mask returned by st_mem is also in patch space but as far as I understand original code it (in the forward method of the original decoder) tansforms mask to 
                    # be per-pixel rather than per-patch i.e. do the same here (= blow up per-patch mask elems by factor of patch_size since mask value is equal for all elems in patch)
                    check_tensor(mask_m, expected_shape=[None, 1, None], finite=True, name="patch level mask")  # [batch_dim, num_leads, num_patches]
                    mask_m = mask_m.repeat_interleave(self.encoders["m0"].patch_size, dim=2)
                    check_tensor(mask_m, expected_shape=[None, 1, None], finite=True, name="sample level mask")  # [batch_dim, num_leads, seq_len (= num_patches * patch_size)]

                    if self.hparams.use_bce_loss:
                        if torch.any(mod_m > 1) or torch.any(mod_m < 0):
                            raise ValueError(
                                "use_bse_loss currently not supported whit data normalization enabled."
                            )
                        loss_m_samples = F.binary_cross_entropy(
                            pred_m, mod_m, reduction="none"
                        )
                        loss_m_samples = (loss_m_samples * mask_m).mean(dim=[1, 2, 3])
                    else:
                        recon_loss = (pred_m - mod_m) ** 2
                        check_tensor(recon_loss, expected_shape=[None, 1, None], finite=True, name="recon_loss")  # [batch_dim, num_leads, seq_len]
                        masked = recon_loss * mask_m
                        check_tensor(masked, expected_shape=[None, 1, None], finite=True, name="masked_recon_loss")  # [batch_dim, num_leads, seq_len]
                        loss_m_samples = torch.mean(
                            (masked) / self.mask_ratio,
                            # EDIT: we are working with data that has one less dimension now (ECG = 1D, images = 2D)
                            dim=[1, 2],
                            # PREV
                            # dim=[1, 2, 3],
                        )
                    loss_m = torch.mean(torch.mul(mod_mask_m, loss_m_samples))
                    losses.append(loss_m.unsqueeze(dim=0))
                    vision_losses.append(loss_m.unsqueeze(dim=0))
                    log_dict[f"{str_set}/loss/rec_loss_{key}"] = loss_m
                else:
                    # handle text loss
                    log_dict[f"{str_set}/loss/rec_loss_{key}"] = text_losses[key]
                    # TODO: add weight?
                    losses.append(text_losses[key].unsqueeze(dim=0))

            # log total loss
            total_loss = torch.cat(losses).mean()
            log_dict[str_set + "/loss/rec_loss"] = total_loss

            # log vision loss
            total_vision_loss = torch.cat(vision_losses).mean()
            log_dict[str_set + "/loss/rec_loss_vision"] = total_vision_loss

            if has_text_modality(self.modality_names):
                total_text_loss = torch.cat(
                    [
                        text_losses[tm].unsqueeze(dim=0)
                        for tm in get_text_modalities(self.modality_names)
                    ]
                ).mean()
                log_dict[str_set + "/loss/rec_loss_text"] = total_text_loss

        cls_mse = self.feats_mse(str_set, latent_heads_out, mod_masks, log_dict)
        cls_cosine = self.feats_cos_sim(str_set, latent_heads_out, mod_masks, log_dict)
        cls_simclr = self.feats_simclr(str_set, latent_heads_out, mod_masks, log_dict)
        if self.regularization_metric == "mse":
            loss_feats_avg = cls_mse
        elif self.regularization_metric == "cosine_sim":
            loss_feats_avg = cls_cosine
        elif self.regularization_metric in ("simclr"):
            loss_feats_avg = cls_simclr
        elif self.regularization_metric == "mix":
            loss_feats_avg = (
                self.a * cls_mse + self.b * cls_cosine + self.c * cls_simclr
            )
            log_dict[str_set + "/loss/w_a"] = self.a
            log_dict[str_set + "/loss/w_b"] = self.b
            log_dict[str_set + "/loss/w_c"] = self.c
            log_dict[str_set + "/loss/mix"] = loss_feats_avg
        else:
            loss_feats_avg = torch.zeros((), device=self.device)
        # loss_feats_avg = self.calc_regularizer(str_set, feats)

        beta_tmp = self.beta_annealing.get_beta_value(
            self.current_epoch,
        )
        total_loss += beta_tmp * loss_feats_avg
        log_dict["beta"] = beta_tmp

        log_dict[str_set + "/loss/loss"] = total_loss

        if not self.training:
            self.log_dict(
                log_dict,
                sync_dist=True,
            )
        elif self.trainer.is_global_zero:
            self.log_dict(
                log_dict,
                sync_dist=True,
                on_step=not self.hparams.sync_logs_on_epoch_end,
                on_epoch=self.hparams.sync_logs_on_epoch_end,
                rank_zero_only=True,
            )
        return total_loss

    def feats_mse(self, str_set, feats, mod_masks, log_dict):
        n_mods = len(feats)
        t_mod_masks = torch.cat([m_val.unsqueeze(0) for m_val in mod_masks.values()])
        t_feats = torch.cat([f_val.unsqueeze(0) for f_val in feats.values()])
        t_feats = nn.functional.normalize(t_feats, dim=-1)
        # the unsqueeze(0) and unsqueeze(1) add dimensions to allow broadcasting between pairs
        t_feats1, t_feats2 = t_feats.unsqueeze(0), t_feats.unsqueeze(1)
        t_mod_masks1, t_mod_masks2 = t_mod_masks.unsqueeze(0), t_mod_masks.unsqueeze(1)
        t_mod_masks_all = torch.logical_and(t_mod_masks1, t_mod_masks2)
        t_feats_diff = ((t_feats1 - t_feats2) ** 2).mean(dim=-1)
        t_diff_all = t_mod_masks_all * t_feats_diff
        t_diff = t_diff_all.sum(dim=[0, 1]) / (n_mods**2)
        mse = t_diff.mean()
        log_dict[str_set + "/loss/cls_mse"] = mse
        return mse

    def feats_cos_sim(self, str_set, feats, mod_masks, log_dict):
        n_mods = len(feats)
        t_mod_masks = torch.cat([m_val.unsqueeze(0) for m_val in mod_masks.values()])
        t_mod_masks1, t_mod_masks2 = t_mod_masks.unsqueeze(0), t_mod_masks.unsqueeze(1)
        t_mod_masks_all = torch.logical_and(t_mod_masks1, t_mod_masks2)
        t_feats = torch.cat([f_val.unsqueeze(0) for f_val in feats.values()])
        t_feats = nn.functional.normalize(t_feats, dim=-1)
        t_feats1, t_feats2 = t_feats.unsqueeze(0), t_feats.unsqueeze(1)
        t_cos_sim = (t_feats1 * t_feats2).sum(dim=-1)
        t_cos_all = t_mod_masks_all * t_cos_sim
        t_nondiags = torch.ones(
            (n_mods, n_mods), device=self.device
        ) - torch.diag_embed(torch.ones(n_mods, device=self.device), dim1=0, dim2=1)
        t_cos = (t_nondiags.unsqueeze(-1) * t_cos_all).sum(dim=[0, 1]) / (
            n_mods**2 - n_mods
        )
        neg_cos_sim = -t_cos.mean()
        log_dict[str_set + "/loss/cls_cos_sim"] = neg_cos_sim
        return neg_cos_sim

    def feats_simclr(self, str_set, feats, mod_masks, log_dict):
        simclr_loss = []
        for (
            key_m,
            feat_m,
        ) in (
            feats.items()
        ):  # TODO: When text is integrated, double check this format still works well
            mod_mask_m = mod_masks[key_m]
            for key_mtilde, feat_mtilde in feats.items():
                if (
                    key_m == key_mtilde
                ):  # Skip computing loss if modalities are identical
                    continue
                mod_mask_mtilde = mod_masks[key_mtilde]
                loss_m_mtilde = self.simclr_loss(
                    feat_m, feat_mtilde, mod_mask_m, mod_mask_mtilde, self.device
                )
                simclr_loss.append(loss_m_mtilde.unsqueeze(0))
        simclr_loss = torch.cat(simclr_loss, dim=0).mean()
        log_dict[str_set + "/loss/cls_simclr"] = simclr_loss
        return simclr_loss
