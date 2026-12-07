from chart_common import make_chart

lengths = [512, 1024, 1536]
series = [
    # PaTH s42/s43 at L512/L1024 corrected to the current Filtered XSum evaluation (7,044 / 3,164 samples), the values
    # used by Table 2 in the main text; s44 and L1536 unchanged. RL per seed: L512 38.62/38.51/38.60, L1024 34.54/34.56/34.73.
    ("PaTH",        "#000000", "--", 2.0, 6, [0.3858, 0.3461, 0.2992], "s", [0.0005, 0.0009, 0.0033]),
    ("K1 ρ=64",     "#0077BB", "-",  2.25, 7, [0.3856, 0.3445, 0.3024], "D", [0.0005, 0.0013, 0.0019]),
    ("K1 ρ=128",    "#EE7733", "-",  2.25, 7, [0.3857, 0.3469, 0.3028], "o", [0.0005, 0.0002, 0.0010]),
    ("K1 ρ=256",    "#009988", "-",  2.25, 7, [0.3851, 0.3460, 0.3018], "^", [0.0004, 0.0005, 0.0031]),
    ("K1 ρ=384",    "#CC3311", "-",  2.25, 7, [0.3859, 0.3461, 0.2998], "v", [0.0008, 0.0006, 0.0010]),
    ("K1 ρ=512",    "#EE3377", "-",  2.25, 7, [0.3849, 0.3472, 0.3028], "P", [0.0004, 0.0002, 0.0020]),
    ("K3 [128,256,384]", "#33BBEE", "-",  2.9, 9, [0.3854, 0.3456, 0.3022], "*", [0.0004, 0.0017, 0.0010]),
]

make_chart(
    title="GPT-2 small: Filtered XSum",
    ylabel="ROUGE-L",
    x_labels=[f"L{l}" for l in lengths],
    series=series,
    ylim=(0.28, 0.40),
    yticks=[0.28,0.30,0.32,0.34,0.36,0.38,0.40],
    out_path="/cl/work5/hongyu-s/transformers/examples/pytorch/language-modeling/paper_results/scale_sweep_charts/small_xsum_scale_sweep_corrected.pdf"
)
