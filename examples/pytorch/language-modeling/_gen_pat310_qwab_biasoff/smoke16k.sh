#!/bin/bash
#SBATCH --job-name=duAq_smoke16k
#SBATCH --output=/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/logs/smoke16k_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:p6000:1
#SBATCH --exclude=elm72,elm26
#SBATCH --cpus-per-task=4
#SBATCH --time=100:00:00
# PAT-310 duAq smoke test for the 16K offset sweep and weight grafting (triton path, 50 samples)
source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; conda activate latest_transformers
export PYTHONPATH=/project/nlp-work5/hongyu-s/transformers/src:/project/nlp-work5/hongyu-s/flash-linear-attention:${PYTHONPATH:-}
export HF_HOME=/cl/work5/hongyu-s/huggingfac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front50_L16384.json --model QWAB_s42 --records /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/mix_medium_K1_rho256_ricker_s42_triton_ckpt15000/L16384/L16384_1.0scale_eval_records_baseline.jsonl --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/smoke16k/QWAB_s42_off0.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front50_L16384.json --model PaTH_s43 --records /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/mix_medium_PA_only_s43_triton_ckpt15000/L16384/L16384_1.0scale_eval_records_baseline.jsonl --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/smoke16k/PaTH_s43_off0.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front50_L16384.json --model QWAB_s42 --offset 8192 --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/smoke16k/QWAB_s42_off8192.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front50_L16384.json --model PaTH_s43 --graft_from QWAB_s43 --graft trans --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/smoke16k/PaTH_s43_graft_trans.json
