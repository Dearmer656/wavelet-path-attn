#!/bin/bash
#SBATCH --job-name=off16k_QWAB_s44
#SBATCH --output=/cl/work5/hongyu-s/tmp_pat310/qwab_offbias/logs/off16k_QWAB_s44_%j.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:p6000:1
#SBATCH --exclude=elm72,elm26
#SBATCH --cpus-per-task=4
#SBATCH --time=100:00:00
# PAT-310 duAq (2): evidence-block offset sweep at L16384, triton path (QWAB bias not applied), 1000 fixed samples, QWAB_s44
source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; conda activate latest_transformers
export PYTHONPATH=/project/nlp-work5/hongyu-s/transformers/src:/project/nlp-work5/hongyu-s/flash-linear-attention:${PYTHONPATH:-}
export HF_HOME=/cl/work5/hongyu-s/huggingfac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model QWAB_s44 --offset 0 --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/offset16k/QWAB_s44_off0.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model QWAB_s44 --offset 1024 --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/offset16k/QWAB_s44_off1024.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model QWAB_s44 --offset 4096 --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/offset16k/QWAB_s44_off4096.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model QWAB_s44 --offset 8192 --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/offset16k/QWAB_s44_off8192.json
python probe_qwab_bias_off.py --L 16384 --impl triton --data /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform_16384_large_pool.jsonl --cond path --ids /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/ids/front1000_L16384.json --model QWAB_s44 --offset 12288 --out /cl/work5/hongyu-s/tmp_pat310/qwab_offbias/offset16k/QWAB_s44_off12288.json
