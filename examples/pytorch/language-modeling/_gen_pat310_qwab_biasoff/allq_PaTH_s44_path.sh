#!/bin/bash
#SBATCH --job-name=allq_PaTH_s44_path
#SBATCH --output=/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/logs/allq_PaTH_s44_path_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:p6000:1
#SBATCH --exclude=elm72,elm26
#SBATCH --cpus-per-task=4
#SBATCH --time=100:00:00
# PAT-310 duAq: attention at every query position (L4096, 100 fixed paper-protocol samples), PaTH_s44_path
source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; conda activate latest_transformers
export PYTHONPATH=/project/nlp-work5/hongyu-s/transformers/src:/project/nlp-work5/hongyu-s/flash-linear-attention:${PYTHONPATH:-}
export HF_HOME=/cl/work5/hongyu-s/huggingfac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling
python probe_attn_allq.py --model PaTH_s44 --cond path --L 4096 --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front500_L4096.json --n 100 --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/allq/PaTH_s44_path_L4096.npz
