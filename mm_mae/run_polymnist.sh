#!/bin/bash

source ~/.bashrc
conda activate mvvae

wandb_entity="suttetho"
project_name="mmmae_polymnist"
group_name="20241202"
dir_experiments="data/Group/suttetho/multimodality/experiments/mmmae"
dir_data_base="data/Projects/Polymnist"
dir_clfs_base="data/Group/suttetho/multimodality/trained_classifiers/PolyMNIST"
# path_inception_weight="data/Group/suttetho/multimodality/inception_v3/pt_inception-2015-12-05-6726825d.pth"
logdir="${dir_experiments}/logs/PolyMNIST"
WD=$(pwd)
config_name="config_mae_pm_ts.yaml"


device="cuda"  # 'cuda' if you are useing a GPU
# models=("joint" "independent") # "indpendent" or "mmvm"
# models=("independent") # "indpendent" or "mmvm"
# models=("mae_independent") # "indpendent" or "mmvm"
models=("mmvm") # "indpendent" or "mmvm"
seeds=(1)
# seeds=(1)
betas=(0.001 0.01 0.1 1.0 10.0)
betas=(0.5 1.0)
batch_sizes=(128)
latent_heads=("True")
regularize_cls_token=("True")
patch_sizes=(2)
n_gpus=2
n_epochs=(1000)
n_epochs_warmup=(100)
# annealing=("exp" "linear" "sigmoid" "cos")
annealing=("cos")
annealing=("sigmoid")
regularizing_metrics=("mse" "cosine_sim")
n_epochs_beta_annealing=(1000)
log_freq_downstream=100
log_freq_plotting=100

# dataset info
evalmodule="PMsharedEvalMAEModule"
dataset_names=("PMtranslated50")
translation_version="50"
dataset_name_zip="PolyMNIST_translated_scale0${translation_version}.zip"
fn_dataset_zip="${dir_data_base}/${dataset_name_zip}"

for dataset in ${dataset_names[@]}; do
for model in ${models[@]}; do
for seed in ${seeds[@]}; do
for beta in ${betas[@]};do
for patch_size in ${patch_sizes[@]};do
for n_e in ${n_epochs[@]};do
for n_e_w in ${n_epochs_warmup[@]};do
for u_l_h in ${latent_heads[@]}; do
for r_c_t in ${regularize_cls_token[@]}; do
for reg_metric in ${regularizing_metrics[@]}; do
for bs in ${batch_sizes[@]}; do
for b_anneal in ${annealing[@]}; do
for n_e_b_a in ${n_epochs_beta_annealing[@]}; do


run_name=""
wandb_logdir=${logdir}
mkdir -p ${wandb_logdir}

sbatch -J MAE_PMtranslated -c 8 -t 24:00:00 --tmp 5G -p gpu --gres=gpu:${n_gpus} --mem-per-cpu=20G \
 --wrap="echo \$TMP; cp ${fn_dataset_zip} \$TMP; cd \$TMP; unzip -oq ${dataset_name_zip}; cd $WD; \
python main_mm_mae.py \
    --config-name=config_mae_pm_${model}_ts \
    ++seed=${seed} \
    ++model.beta=${beta} \
    ++model.use_latent_heads=${u_l_h} \
    ++model.regularize_cls_token=${r_c_t} \
    ++model.regularization_metric=${reg_metric} \
    ++model.beta_annealing=${b_anneal} \
    ++model.beta_n_epochs_annealing=${n_e_b_a} \
    ++model.patch_size=${patch_size} \
    ++training.batch_size=${bs} \
    ++training.n_epochs=${n_e} \
    ++training.n_epochs_warmup=${n_e_w} \
    ++training.num_gpus=${n_gpus} \
    dataset=${dataset} \
    dataset.dir_data_base=\$TMP \
    evalmodule=${evalmodule} \
    ++log.wandb_offline=False \
    ++log.downstream_logging_frequency=${log_freq_downstream} \
    ++log.img_plotting_frequency=${log_freq_plotting} \
    ++log.wandb_local_instance="True" \
    ++log.wandb_entity=${wandb_entity} \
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
done
done
done
done
done
done
done
    # dataset.dir_data_base=${dir_data_base} \

