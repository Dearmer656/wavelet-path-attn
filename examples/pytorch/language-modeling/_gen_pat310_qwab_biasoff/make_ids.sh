#!/bin/bash
#SBATCH --job-name=qwab_off_ids
#SBATCH --output=/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/logs/make_ids_%j.txt
#SBATCH --partition=cpu_short
#SBATCH --exclude=elm72
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; conda activate latest_transformers
export PYTHONPATH=/project/nlp-work5/hongyu-s/transformers/src:/project/nlp-work5/hongyu-s/flash-linear-attention:${PYTHONPATH:-}
export HF_HOME=/cl/work5/hongyu-s/huggingfac
cd /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling
python make_ids_qwab_bias_off.py 4096 /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids
