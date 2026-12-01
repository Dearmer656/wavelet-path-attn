#!/bin/bash
#SBATCH --job-name=duAq_QWAB_s43_off
#SBATCH --output=/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/logs/main_QWAB_s43_off_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:p6000:1
#SBATCH --exclude=elm72,elm26
#SBATCH --cpus-per-task=4
#SBATCH --time=100:00:00
# PAT-310 duAq: QWAB bias on/off probe, GPT-2 medium HotpotQA-Long L4096, fixed subsets (front500 = paper protocol, doc500 = doc order, 100 per placement quintile)
source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; conda activate latest_transformers
export PYTHONPATH=/project/nlp-work5/hongyu-s/transformers/src:/project/nlp-work5/hongyu-s/flash-linear-attention:${PYTHONPATH:-}
export HF_HOME=/cl/work5/hongyu-s/huggingfac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling
python probe_qwab_bias_off.py --model QWAB_s43 --cond off --placement front --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front500_L4096.json --records /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/mix_medium_K1_rho256_ricker_s43_triton_ckpt15000/L4096/L4096_1.0scale_eval_records_baseline.jsonl --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/main/QWAB_s43_off_front500.json
python probe_qwab_bias_off.py --model QWAB_s43 --cond off --placement doc --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/doc500_L4096.json --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/main/QWAB_s43_off_doc500.json
