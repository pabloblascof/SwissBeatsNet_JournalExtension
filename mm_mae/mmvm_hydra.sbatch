#!/bin/bash
#SBATCH --job-name=mmvm
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=72
#SBATCH --account=a-a02
#SBATCH --environment=mmvm

cd data/mmvm/mm_mae
source ../mm_mae-venv/bin/activate
set -x

python main_mm_mae.py --multirun \
	--config-dir="data/mmvm/mm_mae/config" \
	--config-name=config_mae_mimic_mmvm_ts_alps.yaml \
	model.mask_ratio=0.85,0.90 \
	annealing.final_beta=1.0 \
	model.use_latent_heads=True, False \
	model.regularize_cls_token=True, False \
	transformmodule.normalize=True, False \
	transformmodule.resize_crop=True, False \
	training.gradient_clipping=0.5,1.0,5.0 \
	tokenizermodule.mlm_probability=0.15,0.25,0.5,0.75 \
	model.share_weights=True, False\
	base_lr=0.0001,0.00015,

