#!/bin/bash
#SBATCH --job-name=mm_mae_large_dev
#SBATCH --time=01:00:00
#SBATCH --output=data/mmvm/outputs/jobreport_medium16.out
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=4
#SBATCH --gpu-bind=per_task:1
#SBATCH --account=a-a135
JOBREPORT=data/jobreport/jobreport
OUTPUT=data/jobreport/medium_16_nodes
srun --environment=mm_mae \
        --container-workdir=$PWD \
        ${JOBREPORT} -o ${OUTPUT} \
        -- \
       "bash -c ' \
            . venv/bin/activate && \
            python main_mm_mae.py \
            --config-name=config_mae_mimic_mmvm_ar_alps \
            encodermodule=vit_base_encoder_module \
            decodermodule=vit_base_decoder_module \
            textencodermodule=bert_encoder_module \
            textdecodermodule=bert_decoder_module \
            ++training.batch_size=96 \
            ++log.wandb_project_name=ar_jobreport_mm_mae \
            ++training.n_epochs=10 \
            ++training.n_epochs_warmup=2 \
            ++eval.validation_every_n_epochs=5 \
            ++training.num_nodes=16;
        '"
