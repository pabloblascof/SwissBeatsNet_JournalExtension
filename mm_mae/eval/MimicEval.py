from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score

import torch
from typing import List

from einops import rearrange
from utils.generic import (
    get_text_modalities,
    has_text_modality,
    is_text_modality,
)

import sys  
sys.path.append("/local/home/user/ecg_chagas/code/")  
sys.path.append("data/ecg_chagas/code/")   
from team.utils import plot_signals
from utils.generic import prepare_data  # EDIT

class MimicEvalBase:
    def __init__(
        self,
        modality_names: List[str],
        max_iter: int,
        evaluate_lr: bool,
        logging_frequency_lr: int,
        logging_frequency_plots: int,
        clfs: List[str],
        metrics: List[str],
        f_n_jobs: int,
        seed: int,
    ) -> None:
        self.seed = seed
        self.modality_names = modality_names
        self.max_iteration = max_iter
        self.evaluate_lr = evaluate_lr
        self.logging_frequency_lr = logging_frequency_lr
        self.logging_frequency_plots = logging_frequency_plots
        self.clfs = clfs
        self.metrics = metrics
        self.f_n_jobs = f_n_jobs

    def train_clfs(self, encodings, labels):
        pass

    def eval_clfs(self, clfs_dict, encodings, labels, device):
        # check metrics availability
        for metric in self.metrics:
            if metric != "AP" and metric != "AUROC":
                raise NotImplementedError(metric)

        n_labels = labels.shape[1]
        clfs_scores = {}

        for clf_name, trained_clfs in clfs_dict.items():

            # initialize scores as a dict with metrics as keys
            # example: scores['AUROC'][0] return the auroc score for label nr 0
            scores = {}
            for metric in self.metrics:
                scores[metric] = torch.zeros(n_labels, device=device)

            for k in range(0, n_labels):
                clf_k = trained_clfs[k]
                y_pred_k = clf_k.predict(encodings)
                y_pos_probs_k = clf_k.predict_proba(encodings)[:, 1]
                if "AP" in self.metrics:
                    scores["AP"][k] = average_precision_score(labels[:, k], y_pos_probs_k)
                if "AUROC" in self.metrics:
                    scores["AUROC"][k] = roc_auc_score(
                        labels[:, k], y_pos_probs_k
                    )
            clfs_scores[clf_name] = scores
        return clfs_scores

    def train_clf_lr(self, encodings, labels):
        clf = LogisticRegression(max_iter=self.max_iteration).fit(encodings, labels)
        return clf

    def evaluate_conditional_generation(self, out, batch, model):
        return None, None

    # TODO: fix if we want to evaluate conditional generation in the future
    def eval_conditional_generation(self, preds_coherence, labels_val):
        logs = {}
        return logs

    def eval_lr(
        self,
        emb_agg_train,
        emb_uni_train,
        labels_train,
        emb_agg_val,
        emb_uni_val,
        labels_val,
        device,
    ):
        clfs_agg = {}
        clfs_uni = {}
        # train linear clfs on representations that are fed into decoder
        # i.e. after aggregation for joint models
        for _, key in enumerate(self.modality_names):
            emb_agg_m_train = emb_agg_train[key]
            clf_out_m = self.train_clfs(
                emb_agg_m_train,
                labels_train,
            )
            clfs_agg[key] = clf_out_m

        # train linear clfs on representations right after encoders
        # i.e. before aggregation for joint models
        for _, key in enumerate(self.modality_names):
            emb_uni_m_train = emb_uni_train[key]
            clf_enc_m = self.train_clfs(
                emb_uni_m_train,
                labels_train,
            )
            clfs_uni[key] = clf_enc_m

        # validate the linear classifiers
        # on for m, key in enumerate(self.modality_names):
        logs = {}
        for _, key in enumerate(self.modality_names):
            clf_m = clfs_agg[key]
            emb_agg_m_val = emb_agg_val[key]
            scores_m = self.eval_clfs(
                clf_m,
                emb_agg_m_val,
                labels_val,
                device,
            )
            # scores_m : RF -> AUROC -> Label
            for clf_type in self.clfs:
                for metric in self.metrics:
                    logs[f"downstream/aggregated/{key}/{clf_type}/{metric}"] = scores_m[
                        clf_type
                    ][metric].mean()

        for _, key in enumerate(self.modality_names):
            clf_m = clfs_uni[key]
            emb_uni_m_val = emb_uni_val[key]
            scores_m = self.eval_clfs(
                clf_m,
                emb_uni_m_val,
                labels_val,
                device,
            )
            for clf_type in self.clfs:
                for metric in self.metrics:
                    logs[f"downstream/unimodal/{key}/{clf_type}/{metric}"] = scores_m[
                        clf_type
                    ][metric].mean()
        return logs

    def get_training_output(self, training_out):
        pass

    def get_validation_output(self, validation_out):
        pass

    def eval(self, model):
        pass


class MimicMAEEval(MimicEvalBase):
    def __init__(
        self,
        modality_names: List[str],
        max_iter: int,
        evaluate_lr: bool,
        logging_frequency_lr: int,
        logging_frequency_plots: int,
        clfs: List[str],
        metrics: List[str],
        f_n_jobs: int,
        seed: int,
        f_n_estimators: int,
        f_min_samples_split: int,
        f_min_samples_leaf: int,
        f_max_features: str,
        f_max_depth: int,
        f_criterion: str,
        f_bootstrap: bool,
    ) -> None:
        super().__init__(
            modality_names,
            max_iter,
            evaluate_lr,
            logging_frequency_lr,
            logging_frequency_plots,
            clfs,
            metrics,
            f_n_jobs,
            seed,
        )
        self.f_n_estimators = f_n_estimators
        self.f_min_samples_split = f_min_samples_split
        self.f_min_samples_leaf = f_min_samples_leaf
        self.f_max_features = f_max_features
        self.f_max_depth = f_max_depth
        self.f_criterion = f_criterion
        self.f_bootstrap = f_bootstrap

    def train_clfs(self, encodings, labels):
        # check classifier availability
        for clf in self.clfs:
            if clf != "RF" and clf != "LR":
                raise NotImplementedError("Only RF and LR are supported")

        n_labels = labels.shape[1]

        # initialize clf_dict dict with clf as key
        # example:
        # clf_dict['RF'] return a list of Random Forest classifiers trained on each label
        # clf_dict['RF'][0] return a Random Forest trained on label nr 0

        clfs_dict = {}
        for clf in self.clfs:
            clfs_dict[clf] = []

        # train classifiers
        for clf in self.clfs:
            for k in range(0, n_labels):
                # print(k)
                # if logger is not None:  # used in offline eval only
                #     logger.log({f"k": k})
                if clf == "LR":
                    clfs_dict[clf].append(self.train_clf_lr(encodings, labels[:, k]))
                if clf == "RF":
                    clfs_dict[clf].append(
                        RandomForestClassifier(
                            n_estimators=self.f_n_estimators,
                            min_samples_split=self.f_min_samples_split,
                            min_samples_leaf=self.f_min_samples_leaf,
                            max_features=self.f_max_features,
                            max_depth=self.f_max_depth,
                            criterion=self.f_criterion,
                            bootstrap=self.f_bootstrap,
                            n_jobs=self.f_n_jobs,
                        ).fit(encodings, labels[:, k])
                    )
        return clfs_dict

    def get_training_output(self, training_out):
        if len(training_out) == 0:
            return
        enc_out_emb_train = {key: [] for key in self.modality_names}
        labels_train = []
        # select samples for training of classifier
        for idx, train_out in enumerate(training_out):
            enc_embs, labels = train_out

            for _, key in enumerate(self.modality_names):
                if not is_text_modality(key):
                    emb_m = enc_embs[key]["features"]
                    emb_m = emb_m.movedim(0, 1)
                    enc_out_embs_m = enc_out_emb_train[key]
                    enc_out_embs_m.append(emb_m[:, 0, :])
                    enc_out_emb_train[key] = enc_out_embs_m
                else:
                    enc_out_emb_train[key].append(enc_embs[key]["cls_embedding"])
            labels_train.append(labels)

        for _, key in enumerate(self.modality_names):
            enc_out_emb_m_train = enc_out_emb_train[key]
            enc_out_emb_m_train = torch.cat(enc_out_emb_m_train, dim=0)
            enc_out_emb_train[key] = enc_out_emb_m_train
        labels_train = torch.cat(labels_train, dim=0)
        return enc_out_emb_train, labels_train

    def get_validation_output(self, validation_out):
        enc_emb_val = {key: [] for key in self.modality_names}
        labels_val = []
        losses = []
        for idx, val_out in enumerate(validation_out):
            enc_embs, labels = val_out
            for m, key in enumerate(self.modality_names):
                if not is_text_modality(key):
                    emb_m = enc_embs[key]["features"]
                    emb_m = emb_m.movedim(0, 1)
                    enc_emb_m = enc_emb_val[key]
                    enc_emb_m.append(emb_m[:, 0, :])
                    enc_emb_val[key] = enc_emb_m
                else:
                    enc_emb_val[key].append(enc_embs[key]["cls_embedding"])
            labels_val.append(labels)
        for m, key in enumerate(self.modality_names):
            enc_emb_m_val = enc_emb_val[key]
            enc_emb_m_val = torch.cat(enc_emb_m_val, dim=0)
            enc_emb_val[key] = enc_emb_m_val
        labels_val = torch.cat(labels_val, dim=0)
        return enc_emb_val, labels_val

    def eval_lr(
        self,
        emb_train,
        labels_train,
        emb_val,
        labels_val,
        device,
    ):  
        clfs = {}
        # train linear clfs on representations that are fed into decoder
        # i.e. after aggregation for joint models
        for _, key in enumerate(self.modality_names):
            emb_m_train = emb_train[key]
            
            clf_out_m = self.train_clfs(
                emb_m_train,
                labels_train,
            )
            clfs[key] = clf_out_m

        # validate the linear classifiers
        # on for m, key in enumerate(self.modality_names):
        logs = {}
        for _, key in enumerate(self.modality_names):
            clf_m = clfs[key]
            emb_m_val = emb_val[key]
            scores_m = self.eval_clfs(
                clf_m,
                emb_m_val,
                labels_val,
                device,
            )

            # scores_m : RF -> AUROC -> Label
            for clf_type in self.clfs:
                for metric in self.metrics:
                    logs[f"online classifier-probing (non_chagas)/{key}/{clf_type}/{metric}"] = scores_m[clf_type][
                        metric
                    ].mean()
        return logs

    def plot_samples(self, batch, model):
        # EDIT
        mods, _, _, _ = prepare_data(batch, self.modality_names)

        # EDIT
        out = model(mods)
        # PREV
        # out = model(batch)

        mods_rec, masks, _, _, _ = out
        img_logs = {}
        for _, key in enumerate(self.modality_names):
            if not is_text_modality(key):

                # EDIT
                mod_m = mods[key]
                # PREV
                # mod_m = batch[0][key][:n_samples_plot]

                mod_rec_m = mods_rec[key]
                mask_m = masks[key]

                # EDIT: objects returned from st_mem are in patch_space but code operates in object space 
                # i.e. perform that transformation (see mm_mae_mmvm.compute_loss for more details including shape assertions)
                mod_rec_m = model.encoders["m0"].unpatchify(mod_rec_m)
                mask_m = mask_m.repeat_interleave(model.encoders["m0"].patch_size, dim=2)

                masked_recons = mod_rec_m * mask_m
                masked_inputs = mod_m * (1 - mask_m)
                predicted_val_img = masked_recons + masked_inputs

                
                # EDIT: 
                # only plot first batch_item and squeeze away lead_dimension (which is singleton anyways since we are iterating over leads in the for-loop)
                mod_m = mod_m[0].squeeze().cpu()
                masked_inputs = masked_inputs[0].squeeze().cpu()
                predicted_val_img = predicted_val_img[0].squeeze().cpu() 
                # turn time series vectors into 2D plots 
                img_logs[key] = plot_signals([mod_m, masked_inputs, predicted_val_img], ["input", "non-masked input", "recon"])
                
                # PREV
                # img = torch.cat([masked_input_plot, recon_plot, input_plot], dim=0)
                # img = rearrange(img, "(v h1 w1) c h w -> c (h1 h) (w1 v w)", w1=2, v=3)
                # img_logs[key] = img
        return img_logs

    def eval(self, model):
        training_out = model.training_step_outputs
        eval_out = model.validation_step_outputs
        last_validation_batch = model.last_val_batch
        logs = {}
        if len(training_out) > 0:
            emb_train, labels_train = self.get_training_output(training_out)
            training_out.clear()
            emb_val, labels_val = self.get_validation_output(eval_out)
            eval_out.clear()
            scalar_logs = {}
            if self.evaluate_lr:
                if (model.current_epoch + 1) % self.logging_frequency_lr == 0:
                    logs_lr = self.eval_lr(
                        emb_train, labels_train, emb_val, labels_val, model.device
                    )
                    scalar_logs = scalar_logs | logs_lr
                    logs["scalars"] = scalar_logs
            if (model.current_epoch + 1) % self.logging_frequency_plots ==0:
                img_logs = self.plot_samples(last_validation_batch, model)
                logs["imgs"] = img_logs
        return logs