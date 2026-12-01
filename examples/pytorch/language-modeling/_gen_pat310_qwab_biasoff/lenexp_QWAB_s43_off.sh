#!/bin/bash
#SBATCH --job-name=exp1_QWAB_s43_off
#SBATCH --output=/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/logs/lenexp_QWAB_s43_off_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:p6000:1
#SBATCH --exclude=elm72,elm26
#SBATCH --cpus-per-task=4
#SBATCH --time=100:00:00
# PAT-310 duAq exp1: attention vs length (front500 at L512/2048/4096), QWAB_s43_off
source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; conda activate latest_transformers
export PYTHONPATH=/project/nlp-work5/hongyu-s/transformers/src:/project/nlp-work5/hongyu-s/flash-linear-attention:${PYTHONPATH:-}
export HF_HOME=/cl/work5/hongyu-s/huggingfac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling
python probe_qwab_bias_off.py --model QWAB_s43 --cond off --L 512 --placement front --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front500_L512.json --records /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/mix_medium_K1_rho256_ricker_s43_ckpt15000/L512/L512_1.0scale_eval_records_baseline.jsonl --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/lenexp/QWAB_s43_off_L512_front500.json
python probe_qwab_bias_off.py --model QWAB_s43 --cond off --L 2048 --placement front --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front500_L2048.json --records /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/mix_medium_K1_rho256_ricker_s43_ckpt15000/L2048/L2048_1.0scale_eval_records_baseline.jsonl --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/lenexp/QWAB_s43_off_L2048_front500.json
python probe_qwab_bias_off.py --model QWAB_s43 --cond off --L 4096 --placement front --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front500_L4096.json --records /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/mix_medium_K1_rho256_ricker_s43_triton_ckpt15000/L4096/L4096_1.0scale_eval_records_baseline.jsonl --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/lenexp/QWAB_s43_off_L4096_front500.json
