# Original work Copyright (c) Meta Platforms, Inc. and affiliates. <https://github.com/facebookresearch/mae>
# Modified work Copyright 2024 ST-MEM paper authors. <https://github.com/bakqui/ST-MEM>

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# MAE: https://github.com/facebookresearch/mae
# --------------------------------------------------------

import argparse
# EDIT (commented out following line)
# import datetime
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import yaml
from torch.utils.tensorboard import SummaryWriter

import models.encoder as encoder
import util.misc as misc
from engine_downstream import evaluate, train_one_epoch
from util.dataset import build_dataset, get_dataloader
from util.losses import build_loss_fn
from util.misc import NativeScalerWithGradNormCount as NativeScaler
from util.optimizer import get_optimizer_from_config
from util.perf_metrics import build_metric_fn, is_best_metric

import os
import sys  
# make team code imports work using relative paths (s.t. they will also work in the Docker container)
curr_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(curr_dir + "/../..") # this adds "code/" to the path from where "team/" can be found by python  
import wandb  # EDIT
from pytorch_lightning.loggers import WandbLogger  # EDIT
from datetime import timedelta  # EDIT
from team.utils_circular import LoggingWrapper  # EDIT
from team.utils import check_config, get_datetime, merge_configs, load_split_pth, load_mmmae_config_structure  # EDIT
from team.data import get_set, get_loader  # EDIT
from omegaconf import OmegaConf  # EDIT

def main(config_path, run_model_func, output_dir, encoder_path, train_data_path):
    config = load_mmmae_config_structure(config_path, output_dir, train_data_path, encoder_path)

    st_mem_config = config.model

    # EDIT
    date_time = get_datetime()
    run = wandb.init(
        project="ecg_chagas", 
        config=OmegaConf.to_container(config, resolve=True),
        dir="./", 
        name="st-mem_" + date_time, mode="offline"
    )  
    # we are not using lightning in st_mem BUT the logging method from the team code expects a wandb_logger
    logger = WandbLogger(experiment=run)   

    # create logging wrapper
    wrapper = LoggingWrapper(
            logger, 
            ["training", "validation"], 
            config.training.binarization_threshold)
    # EDIT OVER

    misc.init_distributed_mode(st_mem_config['ddp'])

    device = torch.device(st_mem_config['device'])

    # fix the seed for reproducibility
    seed = st_mem_config['seed'] + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = False

    print(config.training.fine_tuning_data_mode)

    # EDIT: use team_dataset
    dataset_train, dataset_valid = get_set(
        data_path=st_mem_config["train_data_path"],
        limit=config.dataset.debug_limit, 
        mode=config.training.fine_tuning_data_mode, 
        target_sr=config.dataset.target_sr,
        preprocessing=config.dataset.preprocessing,
        int_norm=config.dataset.intensity_normalization, 
        standard_len=config.dataset.standard_len, 
        pad_mode=config.dataset.pad_mode,
        heartbeat_mode=config.dataset.heartbeat_mode,
        st_mem_processing=config.dataset.st_mem_processing,
        lazy=config.dataset.lazy,
        num_gpus=config.training.num_gpus,
        split_seed=1)
    data_loader_train = get_loader(dataset_train, st_mem_config["dataloader"]["batch_size"], balanced=True)
    data_loader_valid = get_loader(dataset_valid, st_mem_config["dataloader"]["batch_size"])
    # PREV

    if misc.is_main_process() and st_mem_config['output_dir']:
        output_dir = os.path.join(st_mem_config['output_dir'], st_mem_config['exp_name'])
        os.makedirs(output_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=output_dir)
    else:
        output_dir = None
        log_writer = None

    model_name = st_mem_config['model_name']
    if model_name in encoder.__dict__:
        model = encoder.__dict__[model_name](**st_mem_config['model'])
    else:
        raise ValueError(f'Unsupported model name: {model_name}')

    if st_mem_config['mode'] != "scratch":
        enc_path = st_mem_config["encoder_path"]
        # EDIT
        checkpoint = load_split_pth(enc_path)
        # PREV
        # checkpoint = torch.load(enc_path, map_location='cpu')
        checkpoint_model = checkpoint['model']
        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Remove key {k} from pre-trained checkpoint")
                del checkpoint_model[k]
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)
        # assert set(msg.missing_keys) == {'head.weight', 'head.bias'}

    if st_mem_config['mode'] == "linprobe":
        for _, p in model.named_parameters():
            p.requires_grad = False
        for _, p in model.head.named_parameters():
            p.requires_grad = True

    # EDIT: we are seeing overfitting i.e. only tune final classification head
    if st_mem_config["train"]["freeze_enc"]:
        for name, param in model.named_parameters():
            if not name.startswith("head."):
                param.requires_grad = False

    print("\n" * 10)
    print("trainable layers:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"{name}: {param.shape}")
    print("\n" * 10)
    # EDIT OVER

    model.to(device)

    model_without_ddp = model
    print(f"Model = {model_without_ddp}")

    eff_batch_size = st_mem_config['dataloader']['batch_size'] * st_mem_config['train']['accum_iter'] * misc.get_world_size()

    if st_mem_config['train']['lr'] is None:
        st_mem_config['train']['lr'] = config['training']['base_lr'] * eff_batch_size / 256

    print(f"base lr: {st_mem_config['train']['lr'] * 256 / eff_batch_size}")
    print(f"actual lr: {st_mem_config['train']['lr']}")
    print(f"accumulate grad iterations: {st_mem_config['train']['accum_iter']}")
    print(f"effective batch size: {eff_batch_size}")

    if st_mem_config['ddp']['distributed']:
        model = torch.nn.parallel.DistributedDataParallel(model,
                                                          device_ids=[st_mem_config['ddp']['gpu']])
        model_without_ddp = model.module

    optimizer = get_optimizer_from_config(st_mem_config['train'], model_without_ddp)
    loss_scaler = NativeScaler()
    criterion, output_act = build_loss_fn(st_mem_config['loss'])
    # EDIT
    # using BCELoss or BCELossWithLogits would be preferred since it would more closely resemble the criterion used in team code models but both loss functions
    # have lead to errors when used in st_mem training i.e. since we do not have time at the moment to debug these errors we will stick to what runs (for now at least)
    #
    # for now we are not using ReducedCriterion since it's assertions do not accept the input format that CrossEntropyLoss needs (= a one-hit true label distribution) 
    # but as we have just discussed we for now want to stick with CrossEntropyLoss
    criterion = torch.nn.CrossEntropyLoss(reduction='none')  # we need criterion to return a loss tensor per batch_item (hence no reduction).
    # EDIT
    # ensure that act_fn is softmax since during saving of the predicted labels that are produced in final evaluation
    # we have assumed that the outputs vector is a valid probability distribution
    output_act = torch.nn.Softmax(dim=-1)  
    best_loss = float('inf')
    metric_fn, best_metrics = build_metric_fn(st_mem_config['metric'])
    metric_fn.to(device)

    misc.load_model(st_mem_config, model_without_ddp, optimizer, loss_scaler)

    # Start training

    start_time = time.time()
    use_amp = st_mem_config['train'].get('use_amp', True)
    num_epochs = config.training.fine_tuning_epochs
    for epoch in range(num_epochs):
        if st_mem_config['ddp']['distributed']:
            data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(model,
                                      criterion,
                                      data_loader_train,
                                      optimizer,
                                      device,
                                      epoch,
                                      loss_scaler,
                                      num_epochs,  # EDIT
                                      wrapper,  # EDIT
                                      log_writer,
                                      st_mem_config['train'],
                                      use_amp=use_amp,
                                      num_warmup=config.training.n_epochs_warmup,
                                      train_data_path=st_mem_config["train_data_path"]  # EDIT
                                      )

        valid_stats, metrics = evaluate(model,
                                        criterion,
                                        data_loader_valid,
                                        device,
                                        metric_fn,
                                        output_act,
                                        wrapper,  # EDIT
                                        epoch,  # EDIT
                                        use_amp=use_amp,
                                        train_data_path=st_mem_config["train_data_path"]  # EDIT
                                        )
        curr_loss = valid_stats['loss']
        if output_dir and curr_loss < best_loss:
            best_loss = curr_loss
            misc.save_model(st_mem_config,
                            os.path.join(output_dir, 'best-loss.pth'),
                            epoch,
                            model_without_ddp,
                            optimizer,
                            loss_scaler,
                            metrics={'loss': curr_loss,
                                     **metrics})
        for metric_name, metric_class in metric_fn.items():
            curr_metric = metrics[metric_name]
            print(f"{metric_name}: {curr_metric:.3f}")
            if output_dir and is_best_metric(metric_class, best_metrics[metric_name], curr_metric):
                best_metrics[metric_name] = curr_metric
                misc.save_model(st_mem_config,
                                os.path.join(output_dir, f'best-{metric_name}.pth'),
                                epoch,
                                model_without_ddp,
                                optimizer,
                                loss_scaler,
                                metrics={'loss': valid_stats['loss'],
                                         **metrics})
            print(f"Best {metric_name}: {best_metrics[metric_name]:.3f}")

        if log_writer is not None:
            log_writer.add_scalar('perf/valid_loss', curr_loss, epoch)
            for metric_name, curr_metric in metrics.items():
                log_writer.add_scalar(f'perf/{metric_name}', curr_metric, epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'valid_{k}': v for k, v in valid_stats.items()},
                     **metrics,
                     'epoch': epoch}

        if output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(output_dir, 'log.txt'), mode='a', encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + '\n')

    total_time = time.time() - start_time
    total_time_str = str(timedelta(seconds=int(total_time)))

    # EDIT: save final state of model
    misc.save_model(st_mem_config,
                    os.path.join(output_dir, 'final.pth'),
                    epoch,
                    model_without_ddp,
                    optimizer,
                    loss_scaler,
                    metrics={'loss': valid_stats['loss'],
                                **metrics})
    
    # EDIT: log table on test data using final state of model
    wrapper.log_table(
        test=True,
        model=model,
        run_model_func=run_model_func,
        train_data_path=st_mem_config["train_data_path"])

    print(f"Total training time: {total_time_str}")
    print('Done!')