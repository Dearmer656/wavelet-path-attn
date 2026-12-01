#!/bin/bash
#SBATCH --job-name=qwab_off_smoke
#SBATCH --output=/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/logs/smoke_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:p6000:1
#SBATCH --exclude=elm72,elm26
#SBATCH --cpus-per-task=4
#SBATCH --time=100:00:00
source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; conda activate latest_transformers
export PYTHONPATH=/project/nlp-work5/hongyu-s/transformers/src:/project/nlp-work5/hongyu-s/flash-linear-attention:${PYTHONPATH:-}
export HF_HOME=/cl/work5/hongyu-s/huggingfac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling
I=/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids; O=/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/smoke
python probe_qwab_bias_off.py --model QWAB_s42 --cond on --placement front --ids $I/front50_L4096.json --records /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/mix_medium_K1_rho256_ricker_s42_ckpt15000/L4096/L4096_1.0scale_eval_records_baseline.jsonl --verify --out $O/QWAB_s42_on_front50.json
python probe_qwab_bias_off.py --model QWAB_s42 --cond off --placement front --ids $I/front50_L4096.json --records /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/mix_medium_K1_rho256_ricker_s42_ckpt15000/L4096/L4096_1.0scale_eval_records_baseline.jsonl --verify --out $O/QWAB_s42_off_front50.json
python probe_qwab_bias_off.py --model PaTH_s42 --cond path --placement front --ids $I/front50_L4096.json --records /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/mix_medium_owt_PA_10ep_s42_ckpt15000/L4096/L4096_1.0scale_eval_records_baseline.jsonl --out $O/PaTH_s42_front50.json
python probe_qwab_bias_off.py --model QWAB_s42 --cond on --placement doc --ids $I/doc50_L4096.json --verify --out $O/QWAB_s42_on_doc50.json
python probe_qwab_bias_off.py --model QWAB_s42 --cond off --placement doc --ids $I/doc50_L4096.json --verify --out $O/QWAB_s42_off_doc50.json
