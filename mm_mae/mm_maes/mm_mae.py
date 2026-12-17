import torch
import torch.nn as nn
import pytorch_lightning as pl
import wandb
from utils.generic import move_tensors_to_cpu, prepare_data, transform_outputs
import torch.distributed as dist
from torch.distributed.nn.functional import all_gather

# EDIT
import sys  
sys.path.append("/local/home/user/ecg_chagas/code/")  
sys.path.append("data/ecg_chagas/code/") 
from team.utils_circular import check_tensor

class MMMAE(pl.LightningModule):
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
        sync_logs_on_epoch_end,
        offline_eval=False,
    ):
        super().__init__()

        self.encoders = encoders
        self.decoders = decoders

        self.evaluator = evaluator
        self.offline_eval = offline_eval
        self.num_samples_lr_train = num_samples_lr_train

        self.modality_names = modality_names

        self.batch_size = batch_size
        self.num_nodes = num_nodes
        self.num_gpus = num_gpus
        self.n_epochs = n_epochs
        self.n_epochs_warmup = n_epochs_warmup
        self.base_learning_rate = learning_rate
        self.learning_rate_weight_decay = learning_rate_weight_decay

        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.save_hyperparameters()

        # EDIT
        self.team_logger = None

    def _gather_tensor(self, tensor, concat_dim=0):
        """
        Gathers a tensor from all processes while preserving the autograd graph.
        """
        if dist.is_available() and dist.is_initialized():
            tensor = all_gather(tensor)
            return torch.cat(tensor, dim=concat_dim)
        return tensor
    
    def training_step(self, batch, batch_idx):
        # EDIT
        mods, labels, mod_masks, src = prepare_data(batch, self.modality_names)
        out = self.forward(mods)
        # PREV
        # out = self.forward(batch)
        # mods, labels, mod_masks = batch  # mods, labels, masks = batch

        mods_rec, masks, enc_out, latent_heads_out, text_losses = out
        loss = self.compute_loss(
            "train", mods, mods_rec, masks, latent_heads_out, mod_masks, text_losses
        )
        if self.compute_rec is False: latent_heads_out = {k: v.detach() for k, v in latent_heads_out.items()}
        if (
            len(self.training_step_outputs) * self.batch_size * self.trainer.world_size
            < self.num_samples_lr_train
        ):
            for key in self.modality_names:
                enc_out[key] = {k:v.detach() for k,v in enc_out[key].items() if k in ["features", "cls_embedding"]}
                for k in enc_out[key].keys():
                    if self.trainer.world_size > 1:
                        # Gather tensors across all processes
                        dim = 1 if k == "features" else 0
                        enc_out[key][k] = self._gather_tensor(enc_out[key][k], concat_dim=dim)
                mods_rec[key] = move_tensors_to_cpu(mods_rec[key])
                masks[key] = move_tensors_to_cpu(masks[key])
                enc_out[key] = move_tensors_to_cpu(enc_out[key])
            
            if self.trainer.world_size > 1:
                labels = self._gather_tensor(labels)
            # EDIT
            filtered = self._filter_sources(enc_out, move_tensors_to_cpu(labels), src)
            self.training_step_outputs.append(list(filtered))
            # PREV
            # self.training_step_outputs.append([enc_out, move_tensors_to_cpu(labels)])

        # EDIT
        # no preds or labels here since we are doing unsupervised pre-training
        #
        # HACK:
        # loss returned by loss computation is meaned over batch but logger logs everything (including loss) per batch_item. 
        # since (at the moment at least) logger is not using the per batch_item loss values for anything we simply replicate loss batch_size 
        # many times to make shape assertions in logger pass (alternative would be to re-write loss computation to return un-meaned loss but 
        # that is likely time intensive and currently does not provided any benefits (unless in the future per batch_item loss values are actually used))
        batch_size = src.shape[0]
        self.team_logger.store_logging_data(0, src, None, None, loss.repeat(batch_size).unsqueeze(1), downstream=False)  

        return loss
    
    def validation_step(self, batch, batch_idx):

        # EDIT
        mods, labels, mod_masks, src = prepare_data(batch, self.modality_names)
        out = self.forward(mods)
        # PREV
        # out = self.forward(batch)
        # mods, labels, mod_masks = batch  # mods, labels, masks = batch

        mods_rec, masks, _, latent_heads_out, text_losses = out

        # EDIT
        enc_emb = self.get_encodings(mods)
        # PREV
        # enc_emb = self.get_encodings(batch)

        loss = self.compute_loss(
            "val", mods, mods_rec, masks, latent_heads_out, mod_masks, text_losses
        )
        for key in self.modality_names:
            enc_emb[key] = {k:v.detach() for k,v in enc_emb[key].items() if k in ["features", "cls_embedding"]}
            for k in enc_emb[key].keys():
                if self.trainer.world_size > 1:
                    # Gather tensors across all processes
                    dim = 1 if k == "features" else 0
                    enc_emb[key][k] = self._gather_tensor(enc_emb[key][k], concat_dim=dim)
            enc_emb[key] = move_tensors_to_cpu(enc_emb[key])
        self.last_val_batch = batch
        if self.trainer.world_size > 1:
            labels = self._gather_tensor(labels)
        # EDIT
        filtered = self._filter_sources(enc_emb, move_tensors_to_cpu(labels), src)
        self.validation_step_outputs.append(list(filtered))
        # PREV
        # self.validation_step_outputs.append([enc_emb, move_tensors_to_cpu(labels)])

        # EDIT
        batch_size = src.shape[0]
        self.team_logger.store_logging_data(1, src, None, None, loss.repeat(batch_size).unsqueeze(1), downstream=False)  

        return loss

    # EDIT
    def get_encodings(self, mods):
    # PREV
    # def get_encodings(self, batch):
        # EDIT (commented next line out)
        # data = batch[0]

        enc_out = {}
        for m, key in enumerate(self.modality_names):
            # encode
            # EDIT (commented following line out since masking_ratio is passed as parameter in call to forward_encoder)
            # self.encoders[key].set_mask_ratio(0.0)

            mod_m = mods[key]

            # EDIT (don't need the following three lines)
            # inputs = {}
            # inputs["data"] = mod_m
            # inputs["modality_index"] = m

            # EDIT
            st_mem_enc_out = self.encoders[key].forward_encoder(mod_m, mask_ratio=0.0)
            enc_m_out = transform_outputs(st_mem_enc_out)
            # PREV
            # enc_m_out = self.encoders[key](inputs)

            enc_out[key] = enc_m_out
        return enc_out

    # EDIT: need this to regularly reset team_logger data
    def on_train_epoch_end(self):
        _ = self.team_logger.log(0, downstream=False)
        self.team_logger.reset_logging_data(0)

    def on_validation_epoch_end(self):
        # Only evaluate on rank 0
        if self.trainer.is_global_zero:
            log_dict = {}

            logs = self.evaluator.eval(self)

            if "scalars" in logs:
                for key, value in logs["scalars"].items():
                    log_dict[key] = value
            if "imgs" in logs:
                for key, img in logs["imgs"].items():
                    self.logger.log_image(
                        key=key,
                        images=[wandb.Image(img)],
                    )
            self.log_dict(
                log_dict,
            )
        self.training_step_outputs.clear()  # free memory
        self.validation_step_outputs.clear()  # free memory

        # EDIT
        _ = self.team_logger.log(1, downstream=False)
        self.team_logger.reset_logging_data(1)

    # TODO: include warmup from original codebase
    def configure_optimizers(self):
        effective_bs = self.batch_size * self.num_gpus * self.num_nodes
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.base_learning_rate * effective_bs / 256,
            weight_decay=self.learning_rate_weight_decay,
        )
        lr_scheduler1 = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.5,
            total_iters=self.n_epochs_warmup,
        )
        
        t_max = self.n_epochs - self.n_epochs_warmup
        
        # EDIT: catch misconfigurations early
        assert t_max > 0

        lr_scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=0,
            last_epoch=-1,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[lr_scheduler1, lr_scheduler2],
            milestones=[self.n_epochs_warmup],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }

    # EDIT:
    # only retain embeddings and labels that originate from code_15
    # (as only there we have non_chagas labels which is our target in the online linear regression evaluation)
    def _filter_sources(self, embeddings, labels, sources):
        modality_names = list(embeddings.keys())

        # number of batch items that will survive the filtering
        num_survivors = len(list(filter(lambda x: x == 0, sources)))

        # embeddings: create empty tensors of suitable shape
        shape = embeddings[modality_names[0]]["features"].shape
        remaining_embs = {k: {"features": torch.zeros((shape[0], num_survivors, shape[2]))} for k in modality_names}  # this is the structure of embeddings

        # labels: create empty tensor of suitable shape
        labels_shape = labels.shape  # [batch_size, num_labels]
        remaining_labels = torch.zeros((num_survivors, labels_shape[1]))
        
        batch_dim = sources.shape[0]
        counter = 0
        for batch_item in range(batch_dim):  # iterate over batch
                if sources[batch_item] == 0:  # we have a step that reduces sources to ints (in order to save space) and 0 corresponds to code_15
                    remaining_labels[counter, :] = labels[batch_item]
                    for name in modality_names:
                        remaining_embs[name]["features"][:, counter, :] = embeddings[name]["features"][:, batch_item, :]
                    counter += 1
        
        # assert that shapes of outgoing objects make sense
        assert remaining_labels.shape[0] == num_survivors
        assert remaining_labels.shape[1] == labels.shape[1]
        assert remaining_embs[modality_names[0]]["features"].shape[0] == embeddings[modality_names[0]]["features"].shape[0]
        assert remaining_embs[modality_names[0]]["features"].shape[1] == num_survivors
        assert remaining_embs[modality_names[0]]["features"].shape[2] == embeddings[modality_names[0]]["features"].shape[2]

        return remaining_embs, remaining_labels