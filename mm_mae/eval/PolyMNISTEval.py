import numpy as np
import math
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import torch
from torchvision.utils import make_grid
import torchvision.transforms.functional as t_f
from typing import List

from einops import rearrange


class PolyMNISTEval:
    def __init__(
        self,
        modality_names: List[str],
        max_iter: int,
        evaluate_lr: bool,
        logging_frequency_lr: int,
        logging_frequency_plots: int,
    ) -> None:
        self.modality_names = modality_names
        self.max_iter = max_iter
        self.evaluate_lr = evaluate_lr
        self.logging_frequency_lr = logging_frequency_lr
        self.logging_frequency_plots = logging_frequency_plots

    def train_clf_lr(self, encodings, labels):
        clf = LogisticRegression(max_iter=self.max_iter).fit(
            encodings.cpu(), labels.cpu()
        )
        return clf

    def eval_clf_lr(self, clf, encodings, labels):
        y_pred = clf.predict(encodings.cpu())
        acc = accuracy_score(labels.cpu(), y_pred)
        return np.array(acc)


class PolyMNISTEvalMAE(PolyMNISTEval):
    def __init__(
        self,
        modality_names: List[str],
        max_iter: int,
        evaluate_lr: bool,
        logging_frequency_lr: int,
        logging_frequency_plots: int,
    ) -> None:
        super().__init__(
            modality_names,
            max_iter,
            evaluate_lr,
            logging_frequency_lr,
            logging_frequency_plots,
        )

    def eval_lr(self, enc_train, labels_train, enc_eval, labels_eval):
        # train linear classifiers
        clfs = []
        for m, key in enumerate(self.modality_names):
            enc_out_emb_m_train = enc_train[key]
            clf_out_m_shared = self.train_clf_lr(
                enc_out_emb_m_train,
                labels_train,
            )
            clfs.append(
                clf_out_m_shared
            )  # list of dicts, example: Modality m -> RF -> label l

        # eval linear classifiers
        logs = {}
        for m, key in enumerate(self.modality_names):
            clf_m = clfs[m]
            enc_m_val = enc_eval[key]
            bal_acc_m = self.eval_clf_lr(
                clf_m,
                enc_m_val,
                labels_eval,
            )
            logs[f"downstream/shared/unimodal/{key}"] = bal_acc_m.mean()
        return logs

    def get_training_output(self, training_out):
        if len(training_out) == 0:
            return
        enc_out_emb_train = {key: [] for key in self.modality_names}
        labels_train = []
        # select samples for training of classifier
        for idx, train_out in enumerate(training_out):
            enc_embs, labels = train_out

            for _, key in enumerate(self.modality_names):
                emb_m = enc_embs[key][0]
                emb_m = emb_m.movedim(0, 1)
                enc_out_embs_m = enc_out_emb_train[key]
                enc_out_embs_m.append(emb_m[:, 0, :])
                enc_out_emb_train[key] = enc_out_embs_m
            labels_train.append(labels)

        # for m in range(self.cfg.dataset.num_views):
        for _, key in enumerate(self.modality_names):
            enc_out_emb_m_train = enc_out_emb_train[key]
            enc_out_emb_m_train = torch.cat(enc_out_emb_m_train, dim=0)
            enc_out_emb_train[key] = enc_out_emb_m_train
            labels_train = torch.cat(labels_train, dim=0)
        return enc_out_emb_train, labels_train

    def get_validation_output(self, validation_out):
        enc_emb_val = {key: [] for key in self.modality_names}
        labels_val = []
        for idx, val_out in enumerate(validation_out):
            enc_embs, labels = val_out
            for m, key in enumerate(self.modality_names):
                emb_m = enc_embs[key][0]
                emb_m = emb_m.movedim(0, 1)
                enc_emb_m = enc_emb_val[key]
                enc_emb_m.append(emb_m[:, 0, :])
                enc_emb_val[key] = enc_emb_m
            labels_val.append(labels)
        for m, key in enumerate(self.modality_names):
            enc_emb_m_val = enc_emb_val[key]
            enc_emb_m_val = torch.cat(enc_emb_m_val, dim=0)
            enc_emb_val[key] = enc_emb_m_val
            labels_val = torch.cat(labels_val, dim=0)
        return enc_emb_val, labels_val

    def plot_samples(self, batch, model):
        n_samples_plot = 16
        out = model(batch)
        mods_rec, masks, _, _, _ = out
        img_logs = {}
        for _, key in enumerate(self.modality_names):
            mod_m = batch[0][key][:n_samples_plot]
            mod_rec_m = mods_rec[key][:n_samples_plot]
            mask_m = masks[key][:n_samples_plot]
            predicted_val_img = mod_rec_m * mask_m + mod_m * (1 - mask_m)
            img = torch.cat([mod_m * (1 - mask_m), predicted_val_img, mod_m], dim=0)
            img = rearrange(img, "(v h1 w1) c h w -> c (h1 h) (w1 v w)", w1=2, v=3)
            img_logs[key] = img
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
            if (model.current_epoch + 1) % self.logging_frequency_lr == 0:
                logs_lr = self.eval_lr(emb_train, labels_train, emb_val, labels_val)
                scalar_logs = scalar_logs | logs_lr
                logs["scalars"] = scalar_logs
            if (model.current_epoch + 1) % self.logging_frequency_plots == 0:
                img_logs = self.plot_samples(last_validation_batch, model)
                logs["imgs"] = img_logs
        return logs


class PolyMNISTEvalMAEshared(PolyMNISTEvalMAE):
    def __init__(
        self,
        modality_names: list[str],
        max_iter: int,
        evaluate_lr: bool,
        logging_frequency_lr: int,
        logging_frequency_plots: int,
    ) -> None:
        super().__init__(
            modality_names,
            max_iter,
            evaluate_lr,
            logging_frequency_lr,
            logging_frequency_plots,
        )

    def eval_lr(self, enc_train, labels_train, enc_eval, labels_eval):
        # eval linear classifiers
        logs = {}
        for emb_k, emb_v in enc_train.items():
            # train linear classifiers
            clfs = []
            for m, key in enumerate(self.modality_names):
                enc_out_emb_m_train = emb_v[key]
                clf_out_m_shared = self.train_clf_lr(
                    enc_out_emb_m_train,
                    labels_train,
                )
                clfs.append(
                    clf_out_m_shared
                )  # list of dicts, example: Modality m -> RF -> label l

            for m, key in enumerate(self.modality_names):
                clf_m = clfs[m]
                enc_m_val = enc_eval[emb_k][key]
                bal_acc_m = self.eval_clf_lr(
                    clf_m,
                    enc_m_val,
                    labels_eval,
                )
                logs[f"downstream/shared/unimodal/{emb_k}/{key}"] = bal_acc_m.mean()
        return logs

    def get_training_output(self, training_out):
        if len(training_out) == 0:
            return
        enc_out_emb_cls_train = {key: [] for key in self.modality_names}
        enc_out_emb_all_train = {key: [] for key in self.modality_names}
        labels_train = []
        # select samples for training of classifier
        for idx, train_out in enumerate(training_out):
            enc_embs, labels = train_out

            for _, key in enumerate(self.modality_names):
                emb_m = enc_embs[key]["features"]
                emb_m = emb_m.movedim(0, 1)
                enc_out_embs_cls_m = enc_out_emb_cls_train[key]
                enc_out_embs_cls_m.append(emb_m[:, 0, :])
                enc_out_emb_cls_train[key] = enc_out_embs_cls_m
                enc_out_embs_all_m = enc_out_emb_all_train[key]
                enc_out_embs_all_m.append(emb_m.mean(dim=1))
                enc_out_emb_all_train[key] = enc_out_embs_all_m
            labels_train.append(labels)

        # for m in range(self.cfg.dataset.num_views):
        for _, key in enumerate(self.modality_names):
            enc_out_emb_cls_m_train = enc_out_emb_cls_train[key]
            enc_out_emb_cls_m_train = torch.cat(enc_out_emb_cls_m_train, dim=0)
            enc_out_emb_cls_train[key] = enc_out_emb_cls_m_train
            enc_out_emb_all_m_train = enc_out_emb_all_train[key]
            enc_out_emb_all_m_train = torch.cat(enc_out_emb_all_m_train, dim=0)
            enc_out_emb_all_train[key] = enc_out_emb_all_m_train
        labels_train = torch.cat(labels_train, dim=0)
        enc_embs_train = {"cls": enc_out_emb_cls_train, "all": enc_out_emb_all_train}
        return enc_embs_train, labels_train

    def get_validation_output(self, validation_out):
        enc_emb_cls_val = {key: [] for key in self.modality_names}
        enc_emb_all_val = {key: [] for key in self.modality_names}
        labels_val = []
        for idx, val_out in enumerate(validation_out):
            enc_embs, labels = val_out
            for m, key in enumerate(self.modality_names):
                emb_m = enc_embs[key]["features"]
                emb_m = emb_m.movedim(0, 1)
                enc_emb_cls_m = enc_emb_cls_val[key]
                enc_emb_cls_m.append(emb_m[:, 0, :])
                enc_emb_cls_val[key] = enc_emb_cls_m
                enc_emb_all_m = enc_emb_all_val[key]
                enc_emb_all_m.append(emb_m.mean(dim=1))
                enc_emb_all_val[key] = enc_emb_all_m
            labels_val.append(labels)
        for key in self.modality_names:
            enc_emb_m_cls_val = enc_emb_cls_val[key]
            enc_emb_m_cls_val = torch.cat(enc_emb_m_cls_val, dim=0)
            enc_emb_cls_val[key] = enc_emb_m_cls_val
            enc_emb_m_all_val = enc_emb_all_val[key]
            enc_emb_m_all_val = torch.cat(enc_emb_m_all_val, dim=0)
            enc_emb_all_val[key] = enc_emb_m_all_val
        labels_val = torch.cat(labels_val, dim=0)
        enc_embs_val = {"cls": enc_emb_cls_val, "all": enc_emb_all_val}
        return enc_embs_val, labels_val


class PolyMNISTEvalMAEms(PolyMNISTEvalMAE):
    def __init__(
        self,
        modality_names: list[str],
        max_iter: int,
        evaluate_lr: bool,
        logging_frequency_lr: int,
        logging_frequency_plots: int,
    ) -> None:
        super().__init__(
            modality_names,
            max_iter,
            evaluate_lr,
            logging_frequency_lr,
            logging_frequency_plots,
        )

    def eval_lr(self, enc_train, labels_train, enc_eval, labels_eval):
        labels_shared_train = labels_train["shared"]
        labels_shared_eval = labels_eval["shared"]
        labels_ms_train = labels_train["ms"]
        labels_ms_eval = labels_eval["ms"]
        # train linear classifiers
        # shared classifiers
        clfs_emb_shared = []
        for m, key in enumerate(self.modality_names):
            enc_m_train = enc_train[key]
            clf_out_m_shared = self.train_clf_lr(
                enc_m_train,
                labels_shared_train,
            )
            clfs_emb_shared.append(
                clf_out_m_shared
            )  # list of dicts, example: Modality m -> RF -> label l
        # train modality specific classifiers
        clfs_emb_ms = []
        for m, key in enumerate(self.modality_names):
            enc_m_train = enc_train[key]
            clf_out_m_ms = self.train_clf_lr(
                enc_m_train,
                labels_ms_train[key],
            )
            clfs_emb_ms.append(clf_out_m_ms)

        # eval linear classifiers
        logs = {}
        for m, key in enumerate(self.modality_names):
            clf_shared_m = clfs_emb_shared[m]
            enc_m_val = enc_eval[key]
            bal_acc_m = self.eval_clf_lr(
                clf_shared_m,
                enc_m_val,
                labels_shared_eval,
            )
            logs[f"downstream/shared/unimodal/{key}"] = bal_acc_m.mean()

        for m, key in enumerate(self.modality_names):
            clf_ms_m = clfs_emb_ms[m]
            enc_m_val = enc_eval[key]
            bal_acc_m = self.eval_clf_lr(
                clf_ms_m,
                enc_m_val,
                labels_ms_eval[key],
            )
            logs[f"downstream/ms/{key}"] = bal_acc_m.mean()
        return logs

    def get_training_output(self, training_out):
        if len(training_out) == 0:
            return
        enc_out_emb_train = {key: [] for key in self.modality_names}
        labels_train = {}
        labels_train["shared"] = []
        labels_train["ms"] = {str_m: [] for str_m in self.modality_names}
        # select samples for training of classifier
        for idx, train_out in enumerate(training_out):
            out, batch = train_out
            data, labels, _ = batch
            enc_embs = out[2]

            for _, key in enumerate(self.modality_names):
                emb_m = enc_embs[key][0]
                emb_m = emb_m.movedim(0, 1)
                enc_out_embs_m = enc_out_emb_train[key]
                enc_out_embs_m.append(emb_m[:, 0, :])
                enc_out_emb_train[key] = enc_out_embs_m
                labels_train["ms"][key].append(labels["ms"][key])
            labels_train["shared"].append(labels["shared"])

        # for m in range(self.cfg.dataset.num_views):
        for _, key in enumerate(self.modality_names):
            enc_out_emb_m_train = enc_out_emb_train[key]
            enc_out_emb_m_train = torch.cat(enc_out_emb_m_train, dim=0)
            enc_out_emb_train[key] = enc_out_emb_m_train
        labels_train["shared"] = torch.cat(labels_train["shared"])
        for str_m in self.modality_names:
            labels_train["ms"][str_m] = torch.cat(labels_train["ms"][str_m])
        return enc_out_emb_train, labels_train, data

    def get_validation_output(self, validation_out):
        enc_emb_val = {key: [] for key in self.modality_names}
        labels_val = {}
        labels_val["shared"] = []
        labels_val["ms"] = {str_m: [] for str_m in self.modality_names}
        losses = []
        for idx, val_out in enumerate(validation_out):
            (out, labels, loss) = val_out
            enc_embs = out[2]
            for m, key in enumerate(self.modality_names):
                emb_m = enc_embs[key][0]
                emb_m = emb_m.movedim(0, 1)
                enc_emb_m = enc_emb_val[key]
                enc_emb_m.append(emb_m[:, 0, :])
                enc_emb_val[key] = enc_emb_m
                labels_val["ms"][key].append(labels["ms"][key])
            labels_val["shared"].append(labels["shared"])

            losses.append(loss)
        for m, key in enumerate(self.modality_names):
            enc_emb_m_val = enc_emb_val[key]
            enc_emb_m_val = torch.cat(enc_emb_m_val, dim=0)
            enc_emb_val[key] = enc_emb_m_val

        labels_val["shared"] = torch.cat(labels_val["shared"])
        for str_m in self.modality_names:
            labels_val["ms"][str_m] = torch.cat(labels_val["ms"][str_m])
        return enc_emb_val, labels_val, losses
