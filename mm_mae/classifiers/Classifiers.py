import torch
from torch import nn
from torchmetrics.classification import MultilabelAUROC
from torchmetrics.classification import BinaryAUROC  # EDIT
from mm_maes.mm_mae import MMMAE
import pytorch_lightning as pl

from utils.generic import has_text_modality, remove_text_modalities_from_list, prepare_data, transform_outputs

class CLFTeset():
    def __init__(self):
        raise Exception("This is a test class for CLF, it should not be used in production")

class UnimodalClassifier(pl.LightningModule):
    def __init__(
        self,
        oe_batch_size,
        oe_num_nodes,
        oe_num_gpus,
        oe_n_epochs,
        oe_n_epochs_warmup,
        oe_learning_rate,
        oe_learning_rate_weight_decay,
        oe_encoders,
        oe_target_modality: str,
        oe_num_labels: int,
        oe_checkpoint_init: bool,
        oe_freeze_encoder: bool,
        oe_feature_policy: str,
        oe_ckpt_path: str,
        oe_clf_head_type: str,
        oe_logging_frequency: int,
        oe_modality_names: list,
        oe_auroc_frequency: int,
    ):
        super().__init__()
        self.oe_encoders = oe_encoders
        self.oe_target_modality = oe_target_modality
        self.oe_num_labels = oe_num_labels
        self.oe_checkpoint_init = oe_checkpoint_init
        self.oe_freeze_encoder = oe_freeze_encoder
        self.oe_feature_policy = oe_feature_policy
        self.oe_ckpt_path = oe_ckpt_path
        self.oe_clf_head_type = oe_clf_head_type
        self.oe_logging_frequency = oe_logging_frequency
        self.oe_modality_names = oe_modality_names
        self.oe_batch_size = oe_batch_size
        self.oe_num_nodes = oe_num_nodes
        self.oe_num_gpus = oe_num_gpus
        self.oe_n_epochs = oe_n_epochs
        self.oe_n_epochs_warmup = oe_n_epochs_warmup
        self.oe_base_learning_rate = oe_learning_rate
        self.oe_learning_rate_weight_decay = oe_learning_rate_weight_decay
        self.oe_auroc_frequency = oe_auroc_frequency
        
        self.save_hyperparameters(ignore=["oe_encoders"])

        self.emb_dim = self.oe_encoders[self.oe_target_modality].emb_dim
        self.training_step_outputs = []
        self.validation_step_outputs = []


        if self.oe_clf_head_type == 'non_linear':
            self.classifier = nn.Sequential(
                nn.Linear(self.emb_dim, self.emb_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(self.emb_dim // 2, self.oe_num_labels)
            )
        elif self.oe_clf_head_type == 'linear':
            self.classifier = nn.Sequential(
                nn.Linear(self.emb_dim, self.oe_num_labels),
            )
        else:
            raise Exception("CLF HEAD TYPE NOT SUPPORTED")


        self.loss_fn = nn.BCEWithLogitsLoss()
        self.auroc = MultilabelAUROC(num_labels=oe_num_labels, average=None)
        self.auroc_macro = MultilabelAUROC(num_labels=oe_num_labels, average="macro")

        if self.oe_freeze_encoder:
            for m in self.oe_modality_names:
                for param in self.oe_encoders[m].parameters():
                    param.requires_grad = False
    
    def forward(self, batch):
        data, labels, _ = batch
        self.oe_encoders[self.oe_target_modality].set_mask_ratio(0.0)

        if self.oe_target_modality=='frontal':
            m=0
        elif self.oe_target_modality=='lateral':
            m=1
        else:
            raise Exception("Non Supported Modality")

        inputs = {"data": data[self.oe_target_modality], "modality_index": m} 
        out = self.oe_encoders[self.oe_target_modality](inputs)["features"]

        if self.oe_feature_policy=='cls':
            features = out.movedim(0, 1)[:, 0, :]  # CLS token Original version of the first runs
        elif self.oe_feature_policy=='all':
            features = torch.mean(out.movedim(0, 1), dim=1)
        else:
            raise Exception("Non Supported Feature Policy")

        logits = self.classifier(features)
        return logits, labels

    def training_step(self, batch, batch_idx):
        logits, labels = self.forward(batch)
        loss = self.loss_fn(logits, labels)
        # self.log("offline_eval/train/loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        logits, labels = self.forward(batch)
        loss = self.loss_fn(logits, labels)
        preds = torch.sigmoid(logits)
        # self.auroc.update(preds, labels.int())
        # self.auroc_macro.update(preds, labels.int())
        # self.log("offline_eval/val/loss", loss)
        return loss

    def on_validation_epoch_end(self):
        # auroc_all = self.auroc.compute()
        # auroc_macro = self.auroc_macro.compute()
        # if self.current_epoch % self.oe_auroc_frequency == 0: #performance only
            # for i, v in enumerate(auroc_all):
                # self.log(f"offline_eval/val/auroc_label_{i}", v, sync_dist=True)
            # self.log("offline_eval/val/auroc_macro", auroc_macro, prog_bar=True, sync_dist=True)
        # self.auroc.reset()
        # self.auroc_macro.reset()
        pass
    
    def configure_optimizers(self):
        effective_bs = self.oe_batch_size * self.oe_num_gpus * self.oe_num_nodes
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.oe_base_learning_rate * effective_bs / 256,
            weight_decay=self.oe_learning_rate_weight_decay,
        )
        lr_scheduler1 = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.5,
            total_iters=self.oe_n_epochs_warmup,
        )
        lr_scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.oe_n_epochs - self.oe_n_epochs_warmup,
            eta_min=0,
            last_epoch=-1,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[lr_scheduler1, lr_scheduler2],
            milestones=[self.oe_n_epochs_warmup],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "name": "offline_eval/lr",
            },
        }




class EnsembleClassifier(pl.LightningModule):
    def __init__(
        self,
        oe_batch_size,
        oe_num_nodes,
        oe_num_gpus,
        oe_n_epochs,
        oe_n_epochs_warmup,
        oe_learning_rate,
        oe_learning_rate_weight_decay,
        oe_encoders,
        oe_num_labels: int,
        oe_checkpoint_init: bool,
        oe_freeze_encoder: bool,
        oe_feature_policy: str,
        oe_ckpt_path: str,
        oe_clf_head_type: str,
        oe_logging_frequency: int,
        oe_modality_names: list,
        oe_auroc_frequency: int,
    ):
        super().__init__()

        # EDIT
        self.team_logger = None
        
        self.oe_encoders = oe_encoders
        
        # EDIT: our only downstream label is "chagas"
        oe_num_labels = 1
    
        self.oe_num_labels = oe_num_labels
        self.oe_checkpoint_init = oe_checkpoint_init
        self.oe_freeze_encoder = oe_freeze_encoder
        self.oe_feature_policy = oe_feature_policy
        self.oe_ckpt_path = oe_ckpt_path
        self.oe_clf_head_type = oe_clf_head_type

        self.oe_logging_frequency = oe_logging_frequency
        self.oe_modality_names = oe_modality_names.copy()
        if has_text_modality(self.oe_modality_names):
            remove_text_modalities_from_list(self.oe_modality_names)
            print("Text modality is not supported in the ensemble classifier, removing it from the list of modalities.")
        self.oe_batch_size = oe_batch_size
        self.oe_num_nodes = oe_num_nodes
        self.oe_num_gpus = oe_num_gpus
        self.oe_n_epochs = oe_n_epochs
        self.oe_n_epochs_warmup = oe_n_epochs_warmup
        self.oe_base_learning_rate = oe_learning_rate
        self.oe_learning_rate_weight_decay = oe_learning_rate_weight_decay
        self.oe_auroc_frequency = oe_auroc_frequency
        
        self.save_hyperparameters(ignore=["oe_encoders"])
        self.training_step_outputs = []
        self.validation_step_outputs = []
        # one clf head for each modality
        self.classifiers = nn.ModuleDict()

        for modality in self.oe_modality_names:
            # EDIT
            emb_dim = self.oe_encoders[modality].encoder.width
            # PREV
            # emb_dim = self.oe_encoders[modality].emb_dim
            if oe_clf_head_type == 'non_linear':
                self.classifiers[modality] = nn.Sequential(
                    nn.Linear(emb_dim, emb_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(emb_dim // 2, oe_num_labels)
                )
            elif oe_clf_head_type == 'linear':
                self.classifiers[modality] = nn.Linear(emb_dim, oe_num_labels)
            else:
                raise Exception("CLF HEAD TYPE NOT SUPPORTED")


        # EDIT
        self.loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        # PREV
        # self.loss_fn = nn.BCEWithLogitsLoss()

        # EDIT
        self.auroc = BinaryAUROC()
        # PREV
        # self.auroc = MultilabelAUROC(num_labels=oe_num_labels, average=None)
        # self.auroc_macro = MultilabelAUROC(num_labels=oe_num_labels, average="macro")


        if self.oe_freeze_encoder:
            for m in self.oe_modality_names:
                for param in self.oe_encoders[m].parameters():
                    param.requires_grad = False


    def forward(self, batch):
        data, labels, _, _ = batch
        logits_list = []

        # EDIT
        data, _, _, src = prepare_data(batch, self.oe_modality_names)

        for m_idx, modality in enumerate(self.oe_modality_names):
            if modality not in data or data[modality] is None:
                continue

            # EDIT (comment out the following three lines)
            # self.oe_encoders[modality].set_mask_ratio(0.0)
            # inputs = {"data": data[modality], "modality_index": m_idx} # TODO: make sure that modality_index is correct
            # out = self.oe_encoders[modality](inputs)["features"]

            # EDIT
            mask_ratio = 0
            st_mem_enc_out = self.oe_encoders[modality].forward_encoder(data[modality], mask_ratio)
            out = transform_outputs(st_mem_enc_out)["features"]

            if self.oe_feature_policy == 'cls':
                feat = out.movedim(0, 1)[:, 0, :]
            elif self.oe_feature_policy == 'all':
                feat = torch.mean(out.movedim(0, 1), dim=1)
            else:
                raise Exception("Unsupported feature policy")

            logits = self.classifiers[modality](feat)
            logits_list.append(logits)

        logits_ensemble = torch.stack(logits_list).mean(dim=0)
        # EDIT
        return logits_ensemble, labels, src
        # PREV
        # return logits_ensemble, labels

    def training_step(self, batch, batch_idx):
        # EDIT
        logits, labels, src = self.forward(batch)
        # PREV
        # logits, labels = self.forward(batch)

        loss = self.loss_fn(logits, labels)
        
        # EDIT
        # self.team_logger.store_logging_data(0, src, logits, labels, loss, downstream=True)

        # EDIT: rest of function expects mean-ed loss
        loss = loss.mean() 

        # self.log("offline_eval/train/loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):

        # EDIT
        logits, labels, src = self.forward(batch)
        # PREV
        # logits, labels = self.forward(batch)

        loss = self.loss_fn(logits, labels)
        preds = torch.sigmoid(logits)
        # self.auroc.update(preds, labels.int())
        # EDIT (comment out)
        # self.auroc_macro.update(preds, labels.int())

        # EDIT: 
        # self.team_logger.store_logging_data(1, src, logits, labels, loss, downstream=True)

        # EDIT: rest of function expects mean-ed loss
        loss = loss.mean() 

        # self.log("offline_eval/val/loss", loss)
        return loss
    
    # EDIT: need this for logging 
    def on_train_epoch_end(self):
        # avg_loss = self.team_logger.log(0, downstream=True)
        # self.team_logger.reset_logging_data(0)
        pass

    def on_validation_epoch_end(self):
        # auroc_all = self.auroc.compute()
        
        # EDIT
        # auroc_all = auroc_all.unsqueeze(0)

        # EDIT (comment out)
        # auroc_macro = self.auroc_macro.compute()

        # if self.current_epoch % self.oe_auroc_frequency == 0: #performance only
            # for i, v in enumerate(auroc_all):
                # self.log(f"offline_eval/val/auroc_label_{i}", v, sync_dist=True)
            # EDIT (comment out)
            # self.log("offline_eval/val/auroc_macro", auroc_macro, prog_bar=True, sync_dist=True)
        # self.auroc.reset()
        # EDIT (comment out)
        # self.auroc_macro.reset()

        # EDIT
        # avg_loss = self.team_logger.log(1, downstream=True)
        # self.team_logger.reset_logging_data(1)
        pass
    
    def configure_optimizers(self):
        effective_bs = self.oe_batch_size * self.oe_num_gpus * self.oe_num_nodes
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.oe_base_learning_rate * effective_bs / 256,
            weight_decay=self.oe_learning_rate_weight_decay,
        )
        lr_scheduler1 = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.5,
            total_iters=self.oe_n_epochs_warmup,
        )
        lr_scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.oe_n_epochs - self.oe_n_epochs_warmup,
            eta_min=0,
            last_epoch=-1,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[lr_scheduler1, lr_scheduler2],
            milestones=[self.oe_n_epochs_warmup],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "name": "offline_eval/lr",
            },
        }