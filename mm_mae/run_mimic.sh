#!/bin/bash

source ~/.bashrc
conda activate mvvae

wandb_entity="suttetho"
project_name="mmvm_mimic"
group_name="20241128"
dir_experiments="data/Group/suttetho/multimodality/experiments/"
dir_data_base="data/Projects/mimic-cxr/physionet.org/files/mimic-cxr-jpg/2.0.0"
dir_cache="${dir_data_base}/cache"
dir_clfs_base="data/Group/suttetho/multimodality/trained_classifiers/PolyMNIST"
# path_inception_weight="data/Group/suttetho/multimodality/inception_v3/pt_inception-2015-12-05-6726825d.pth"
logdir="${dir_experiments}/logs/mimic-cxr"
WD=$(pwd)


device="cuda"  # 'cuda' if you are useing a GPU
# models=("mae_joint" "mae_independent") # "indpendent" or "mmvm"
models=("mmvm") # "indpendent" or "mmvm"
# models=("mae_mmvm") # "indpendent" or "mmvm"
seeds=(1)
# seeds=(1)
# betas=(0.001 0.01 0.1 1.0 10.0)
betas=(1.0)
batch_sizes=(256)
n_gpus=4
n_epochs=(300)
n_epochs_warmup=(30)

# dataset info
img_size=256
dataset="Mimic_cxr"
dataset_type="folder"
dataset_version="all_combi_missing"
dataset_name_zip="files${img_size}.zip"
image_folder="files${img_size}"
fn_dataset_zip="${dir_data_base}/${dataset_name_zip}"
fn_metadata="${dir_data_base}/metadata_${dataset_version}.csv"

for model in ${models[@]}; do
for seed in ${seeds[@]}; do
for beta in ${betas[@]};do
for n_e in ${n_epochs[@]};do
for n_e_w in ${n_epochs_warmup[@]};do
for bs in ${batch_sizes[@]}; do


run_name=""
wandb_logdir=${logdir}
mkdir -p ${wandb_logdir}

echo "submit job"
sbatch -J mm_mae_mimic -c 16 -t 48:00:00 --tmp 180G -p gpu --gres=gpu:rtx4090:${n_gpus} --mem-per-cpu=40G \
  --wrap="echo \$TMP; cp ${fn_dataset_zip} \$TMP; cd \$TMP; unzip -oq ${dataset_name_zip}; cd ${WD}; \
python main_mm_mae.py \
    --config-name=config_mae_mimic_${model}_ts \
    ++seed=${seed} \
    ++model.beta=${beta} \
    ++training.batch_size=${bs} \
    ++training.n_epochs=${n_e} \
    ++training.n_epochs_warmup=${n_e_w} \
    ++training.num_gpus=${n_gpus} \
    dataset.dir_data=\$TMP/${image_folder} \
    dataset.dir_cache=${dir_cache} \
    dataset.studies_policy=${dataset_version} \
    dataset.type=${dataset_type} \
    ++log.wandb_run_name=${run_name} \
    ++log.wandb_group=${group_name} \
    ++log.wandb_project_name=${project_name} \
    ++log.dir_logs=${wandb_logdir}"
done
done
done
done
done
done
