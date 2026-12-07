#!/bin/bash
#SBATCH --job-name=regen_small_xsum_corrected
#SBATCH --output=/cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/log_file/train/%j_regen_small_xsum_corrected.txt
#SBATCH --partition=lang_cpu_long
#SBATCH --account=lang
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=0:10:00
set -euxo pipefail
set +u; source /home/is/hongyu-s/miniconda3/etc/profile.d/conda.sh; conda activate latest_transformers; set -u
cd /cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/paper_results/scale_sweep_charts
python plot_small_xsum_sweep_corrected.py
python -c "import fitz; d=fitz.open('small_xsum_scale_sweep_corrected.pdf'); d[0].get_pixmap(dpi=110).save('small_xsum_scale_sweep_corrected.png'); d=fitz.open('small_xsum_scale_sweep.pdf'); d[0].get_pixmap(dpi=110).save('small_xsum_scale_sweep_original.png')"
