#!/bin/bash
#SBATCH --job-name=ropeqx_ropeqwab_run1_s44
#SBATCH --output=/cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/pat310_rope_qwab_reeval/xsum/logs/%j_ropeqwab_run1_s44.txt
#SBATCH --partition=gpu_long
#SBATCH --gres=gpu:p6000:1
#SBATCH --exclude=elm72,elm26
#SBATCH --cpus-per-task=4
#SBATCH --time=100:00:00
# PAT-310 duAq: Filtered XSum (L512/1024/1536, bs 16/8/4, same args as the Table 1 RoPE XSum evals) for ropeqwab_run1_s44,
# evaluated with the code version it was trained with (aee705ce69, worktree /cl/work5/hongyu-s/wt_rope_qwab/aee705ce69), checkpoint-15000.
set -euxo pipefail
set +u; source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; conda activate latest_transformers; set -u
export PYTHONPATH=/cl/work5/hongyu-s/wt_rope_qwab/aee705ce69/src:/project/nlp-work5/hongyu-s/flash-linear-attention${PYTHONPATH:+:${PYTHONPATH}}
export HF_HOME=/cl/work5/hongyu-s/huggingfac HF_DATASETS_CACHE=/cl/work5/hongyu-s/huggingfac/datasets WANDB_DISABLED=true WANDB_MODE=disabled SKIP_FENICE=1 SKIP_SUMMAC=1
cd /cl/work5/hongyu-s/wt_rope_qwab/aee705ce69/examples/pytorch/language-modeling
CSV=/cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/pat310_rope_qwab_reeval/xsum/ropeqwab_run1_s44_${SLURM_JOB_ID}.csv
echo "block_size,batch_size,rouge1,rouge2,rougeL,count" > "${CSV}"
BS=(512 1024 1536); BAT=(16 8 4)
for i in 0 1 2; do
  OUT=/cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/hotpot_long/results_uniform/pat310_rope_qwab_reeval/xsum/ropeqwab_run1_s44/bs_${BS[$i]}; mkdir -p "${OUT}"
  python -m torch.distributed.run --nproc_per_node=1 --master_port=$(( 19800 + SLURM_JOB_ID % 1000 + i )) ./run_clm.py --model_type gpt2 --tokenizer_name gpt2 --model_name_or_path /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/runs/rotary_qwab_mix_finetune/s44/checkpoint-15000 --attn_implementation eager --pe_method rotary --wavelet_router True --router_band_num 8 --scale_range 0 16 --wavelet_mode logit_bias_ctxscale_shift_v0 --wavelet_baseline_use False --use_beta_modulation False --use_soft_wavelet_fox False --single_A_B True --num_harmonics 1 --share_freq_across_heads True --block_size ${BS[$i]} --dataset_name xsum --dataset_config_name default --validation_file /cl/work5/hongyu-s/fact-check-summarization/xsum_test_filter_level2_official_style.jsonl --do_eval --per_device_eval_batch_size ${BAT[$i]} --output_dir "${OUT}" --overwrite_output_dir --xsum_bucket_size 512 --xsum_bucket_apply_to eval_test --report_to none --load_best_model_at_end False --seed 42
  python3 -c "import json; d=json.load(open('${OUT}/eval_results.json')); print('${BS[$i]},${BAT[$i]},%s,%s,%s,%s' % tuple(d.get(k) for k in ('eval_rouge1','eval_rouge2','eval_rougeL','eval_count')))" >> "${CSV}"
done
cat "${CSV}"
