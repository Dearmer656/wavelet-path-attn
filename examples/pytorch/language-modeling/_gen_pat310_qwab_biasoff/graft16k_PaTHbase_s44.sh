#!/bin/bash
#SBATCH --job-name=graft16k_P_s44
#SBATCH --output=/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/logs/graft16k_P_s44_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:p6000:1
#SBATCH --exclude=elm72,elm26
#SBATCH --cpus-per-task=4
#SBATCH --time=100:00:00
# PAT-310 duAq (3): weight grafting QWAB_s44 -> PaTH_s44 (same pretrained init), L16384 triton, 1000 fixed samples
source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; conda activate latest_transformers
export PYTHONPATH=/project/nlp-work5/hongyu-s/transformers/src:/project/nlp-work5/hongyu-s/flash-linear-attention:${PYTHONPATH:-}
export HF_HOME=/cl/work5/hongyu-s/huggingfac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model PaTH_s44 --graft_from QWAB_s44 --graft trans --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/graft16k/PaTH_s44+QWAB_trans.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model PaTH_s44 --graft_from QWAB_s44 --graft qk --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/graft16k/PaTH_s44+QWAB_qk.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model PaTH_s44 --graft_from QWAB_s44 --graft vo --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/graft16k/PaTH_s44+QWAB_vo.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model PaTH_s44 --graft_from QWAB_s44 --graft mlp --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/graft16k/PaTH_s44+QWAB_mlp.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model PaTH_s44 --graft_from QWAB_s44 --graft ln --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/graft16k/PaTH_s44+QWAB_ln.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model PaTH_s44 --graft_from QWAB_s44 --graft trans@0-7 --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/graft16k/PaTH_s44+QWAB_trans_L0-7.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model PaTH_s44 --graft_from QWAB_s44 --graft trans@8-15 --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/graft16k/PaTH_s44+QWAB_trans_L8-15.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model PaTH_s44 --graft_from QWAB_s44 --graft trans@16-23 --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/graft16k/PaTH_s44+QWAB_trans_L16-23.json
