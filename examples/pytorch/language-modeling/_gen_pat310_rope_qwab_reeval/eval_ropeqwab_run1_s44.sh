#!/bin/bash
#SBATCH --job-name=ropeq_ropeqwab_run1_s44
#SBATCH --output=/cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/pat310_rope_qwab_reeval/logs/%j_ropeqwab_run1_s44.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:a6000:1
#SBATCH --exclude=elm72,elm26
#SBATCH --cpus-per-task=4
#SBATCH --time=100:00:00
# PAT-310 duAq: re-evaluate ropeqwab_run1_s44 with the code version it was trained with (aee705ce69, git worktree /cl/work5/hongyu-s/wt_rope_qwab/aee705ce69),
# current paper eval protocol: hotpot_long_dev_uniform.jsonl (evidence first), L512/2048/4096, checkpoint-15000.
set -euxo pipefail
source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; set +u; conda activate latest_transformers; set -u
export PYTHONPATH=/cl/work5/hongyu-s/wt_rope_qwab/aee705ce69/src:/project/nlp-work5/hongyu-s/flash-linear-attention:${PYTHONPATH:-}
export HF_HOME=/cl/work5/hongyu-s/huggingfac HF_DATASETS_CACHE=/cl/work5/hongyu-s/huggingfac/datasets WANDB_DISABLED=true WANDB_MODE=disabled
cd /cl/work5/hongyu-s/wt_rope_qwab/aee705ce69/examples/pytorch/language-modeling
python -c "import transformers, os; print(\"transformers from\", os.path.dirname(transformers.__file__))"
for L in 512 2048 4096; do
  O=/cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/pat310_rope_qwab_reeval/ropeqwab_run1_s44/L$L; mkdir -p $O
  python -m torch.distributed.run --nproc_per_node=1 --master_port=$((17000 + SLURM_JOB_ID % 1000 + L % 97)) ./run_clm.py --model_type gpt2 --tokenizer_name gpt2 --model_name_or_path /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/runs/rotary_qwab_mix_finetune/s44/checkpoint-15000 --pe_method rotary --attn_implementation eager --wavelet_router True --router_band_num 8 --scale_range 0 16 --wavelet_mode logit_bias_ctxscale_shift_v0 --use_beta_modulation False --use_soft_wavelet_fox False --wavelet_baseline_use False --single_A_B True --num_harmonics 1 --share_freq_across_heads True --dataset_name hotpot_qa --dataset_config_name distractor --hotpot_long_jsonl /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/data/hotpot_long_dev_uniform.jsonl --hotpot_long_lengths $L --do_eval --block_size $L --per_device_eval_batch_size 4 --output_dir $O --overwrite_output_dir --logging_dir $O/log --report_to none --load_best_model_at_end False --seed 44
done
