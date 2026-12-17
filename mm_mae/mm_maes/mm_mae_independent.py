import torch
from mm_maes.mm_mae import MMMAE
import warnings
from utils.generic import (
    get_text_modalities,
    has_text_modality,
    is_text_modality,
    remove_text_modalities_from_list,
)


class MMindependentMAE(MMMAE):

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
        mask_ratio,
        compute_rec,
        sync_logs_on_epoch_end,
        log_debug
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
        self.mask_ratio = mask_ratio
        self.compute_rec = compute_rec
        self.log_debug = log_debug
        self.save_hyperparameters()

    def forward(self, batch):
        data = batch[0]
        # encode modalities
        enc_out = {}
        # decode modalities
        masks = {}
        mods_rec = {}
        text_losses = {}

        for m, key in enumerate(self.modality_names):

            # encode
            self.encoders[key].set_mask_ratio(self.mask_ratio)
            mod_m = data[key]
            inputs = {}
            inputs["data"] = mod_m
            inputs["modality_index"] = m
            e_m_out = self.encoders[key](inputs)  # mod_m for text must be a dict
            enc_out[key] = e_m_out

            # get encoder decoder outputs
            if not is_text_modality(key):
                # vision modality
                if self.log_debug:
                    self.log(key + "_bad_patches_ratio", e_m_out["bad_patches_ratio"])
                    self.log(key + "_max_bad_patches_imgs", e_m_out["max_bad_patches_imgs"])
                inputs = e_m_out
                inputs["modality_index"] = m
                dec_m_out = self.decoders[key](inputs=inputs)
                mods_rec[key] = dec_m_out["img"]
                masks[key] = dec_m_out["mask"]
                text_losses[key] = None
            else:
                # text modality
                mods_rec[key] = None
                masks[key] = None
                text_losses[key] = e_m_out["loss"]
        # we return latent_heads_out = None
        return mods_rec, masks, enc_out, None, text_losses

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
                    loss_m_samples = torch.mean(
                        ((pred_m - mod_m) ** 2 * mask_m) / self.mask_ratio,
                        dim=[1, 2, 3],
                    )  # TODO CHECK: copied from the mmvm loss
                    loss_m = torch.mean(torch.mul(mod_mask_m, loss_m_samples))
                    losses.append(loss_m.unsqueeze(dim=0))
                    vision_losses.append(loss_m.unsqueeze(dim=0))
                    log_dict[f"{str_set}/loss/rec_loss_{key}"] = loss_m
                else:
                    # handle text loss
                    log_dict[f"{str_set}/loss/rec_loss_{key}"] = text_losses[key]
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
        if self.trainer.is_global_zero:
            self.log_dict(
                log_dict,
                sync_dist=True,
                on_step=not self.hparams.sync_logs_on_epoch_end,
                on_epoch=self.hparams.sync_logs_on_epoch_end,
                rank_zero_only=True,
            )

        return total_loss
