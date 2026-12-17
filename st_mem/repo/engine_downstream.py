# Original work Copyright (c) Meta Platforms, Inc. and affiliates. <https://github.com/facebookresearch/mae>
# Modified work Copyright 2024 ST-MEM paper authors. <https://github.com/bakqui/ST-MEM>

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import math
import sys
from typing import Dict, Iterable, Optional, Tuple

import torch
import torchmetrics

import util.misc as misc
import util.lr_sched as lr_sched

import os
import sys  
# make team code imports work using relative paths (s.t. they will also work in the Docker container)
curr_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(curr_dir + "/../..") # this adds "code/" to the path from where "team/" can be found by python  
from team.utils_circular import check_tensor  # EDIT

def train_one_epoch(model: torch.nn.Module,
                    criterion: torch.nn.Module,
                    data_loader: Iterable,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device,
                    epoch: int,
                    loss_scaler,
                    num_epochs,
                    logger,  # EDIT
                    log_writer=None,
                    config: Optional[dict] = None,
                    use_amp: bool = True,
                    num_warmup: int = 0,  # EDIT
                    train_data_path = None  # EDIT
                    ) -> Dict[str, float]:    
    model.train()
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = config['accum_iter']
    max_norm = config['max_norm']

    optimizer.zero_grad()

    if log_writer is not None:
        print(f'log_dir: {log_writer.log_dir}')

    # EDIT
    for data_iter_step, (samples, targets, sources, _) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
    # PREV
    # for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples, targets = _transform(samples, targets)  # EDIT

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, config, num_epochs, num_warmup)
        
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):

            outputs = model(samples)
            loss = criterion(outputs, targets)

            # EDIT
            check_tensor(samples, expected_shape=[None, None, 12], finite=True)  # batch_size, sample length (depends on config), 12 leads
            check_tensor(outputs, expected_shape=[None, 2], finite=True)  # batch_size, 2
            check_tensor(targets, expected_shape=[None], finite=True)  # batch_size
            check_tensor(loss, expected_shape=[None], finite=True)  # batch_size

        # EDIT
        # used ":1" before but that removed the second dimension of outputs so we are using "1:2" now to keep that dimension
        #
        # since we for currently use a different loss function (see main_downstream for explanation why) in st_mem than
        # the models in team code (e.g. resnet) the loss tensor returned by the criterion used in st_mem requires an unsqueeze operation
        # to match the shape assertion (designed for loss tensors returned by the criterion used in team code) present in the following function 
        # 
        # targets also needs to be unsqueezed at dimension one to fit tensor shape checking
        logger.store_logging_data(0, sources, outputs[: , 1:2], targets.unsqueeze(1), loss.unsqueeze(1), downstream=True)
        loss = loss.mean()  # EDIT: since the edited criterion return loss per batch_item we need to mean here 

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss,
                    optimizer,
                    clip_grad=max_norm,
                    parameters=model.parameters(),
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        lr = optimizer.param_groups[0]['lr']
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((epoch + data_iter_step / len(data_loader)) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    # EDIT
    _ = logger.log(0, downstream=True)
    logger.reset_logging_data(0)
    # EDIT OVER

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module,
             criterion: torch.nn.Module,
             data_loader: Iterable,
             device: torch.device,
             metric_fn: torchmetrics.Metric,
             output_act: torch.nn.Module,
             logger,  # EDIT
             epoch,  # EDIT
             target_dtype: torch.dtype = torch.long,
             use_amp: bool = True,
             test=None,  # EDIT
             train_data_path = None  # EDIT
             ) -> Tuple[Dict[str, float], Dict[str, float]]:
    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'

    # EDIT
    for samples, targets, sources, _ in metric_logger.log_every(data_loader, 10, header):
    # PREV
    # for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples, targets = _transform(samples, targets)  # EDIT

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            if samples.ndim == 4:  # batch_size, n_drops, n_channels, n_frames
                logits_list = []
                for i in range(samples.size(1)):
                    logits = model(samples[:, i])
                    logits_list.append(logits)
                logits_list = torch.stack(logits_list, dim=1)
                outputs_list = output_act(logits_list)
                logits = logits_list.mean(dim=1)
                outputs = outputs_list.mean(dim=1)
            else:
                logits = model(samples)
                outputs = output_act(logits)
            loss = criterion(logits, targets)

            # EDIT
            check_tensor(samples, expected_shape=[None, None, 12], finite=True)  # batch_size, sample length (depends on config), 12 leads
            check_tensor(logits, expected_shape=[None, 2], finite=True)  # batch_size, 2
            check_tensor(outputs, expected_shape=[None, 2], finite=True)  # batch_size, 2
            check_tensor(targets, expected_shape=[None], finite=True)  # batch_size
            check_tensor(loss, expected_shape=[None], finite=True)  # batch_size
        
        # EDIT
        logger.store_logging_data(1, sources, outputs[: , 1:2], targets.unsqueeze(1), loss.unsqueeze(1), downstream=True)  
        loss = loss.mean()  # EDIT: since the edited criterion return loss per batch_item we need to mean here  

        outputs = misc.concat_all_gather(outputs)
        targets = misc.concat_all_gather(targets).to(dtype=target_dtype)

        metric_fn.update(outputs, targets)
        metric_logger.meters['loss'].update(loss.item(), n=samples.size(0))

    metric_logger.synchronize_between_processes()
    valid_stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    metrics = metric_fn.compute()
    if isinstance(metrics, dict):  # MetricCollection
        metrics = {k: v.item() for k, v in metrics.items()}
    else:
        metrics = {metric_fn.__class__.__name__: metrics.item()}
    metric_str = "  ".join([f"{k}: {v:.3f}" for k, v in metrics.items()])
    metric_str = f"{metric_str} loss: {metric_logger.loss.global_avg:.3f}"
    print(f"* {metric_str}")
    metric_fn.reset()

    # EDIT
    if not test:  # for now only log on validation data
        _ = logger.log(1, downstream=True)
    logger.reset_logging_data(1)
    # EDIT OVER

    return valid_stats, metrics

# EDIT: make data returned by team_dataset work with st_mem code
def _transform(samples, targets):
    # the labels come out of the dataset in the correct shape (we have a tensor assertion there)
    # but once they are collated and show up here they have a superfluous singleton dimension
    targets = targets.squeeze(1)
    # team_dataset returns labels in torch.float32 but st_mem needs long
    targets = targets.long()
    return samples, targets