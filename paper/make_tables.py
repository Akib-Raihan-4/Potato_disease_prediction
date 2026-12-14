"""Build tables and figures of the IEEE potato paper from benchmark.py's summary.json.
Usage (from paper/): python text.py && python make_tables.py ../results/summary.json template.tex text.json potato_leaf_disease.tex"""
import json, sys

S = json.load(open(sys.argv[1]))
tpl = open(sys.argv[2]).read()
text = json.load(open(sys.argv[3]))
M = ["compact_cnn", "mobilenetv2_frz", "mobilenetv2_ft", "efficientnetb0_ft", "resnet50_ft"]
NAME = {"compact_cnn": "Compact CNN", "mobilenetv2_frz": "MobileNetV2-frozen", "mobilenetv2_ft": "MobileNetV2-FT",
        "efficientnetb0_ft": "EfficientNet-B0-FT", "resnet50_ft": "ResNet-50-FT"}
C = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]
CN = ["Early blight", "Late blight", "Healthy"]
CORR = ["noise", "blur", "dark", "low_contrast", "jpeg", "occlusion"]
CORRN = ["Noise", "Blur", "Dark", "Low con.", "JPEG", "Occl."]
counts, n = S["counts"], S["n"]


def pm(v, p=2):
    return f"{100*v[0]:.{p}f}$\\pm${100*v[1]:.{p}f}"


data_rows = [f"{cn} & {c:,} & {c*0.8*0.85:.0f} & {c*0.8*0.15:.0f} & {c*0.2:.0f} \\\\" for cn, c in zip(CN, counts)]
data_rows.append(f"\\midrule\nTotal & {n:,} & {n*0.8*0.85:.0f} & {n*0.8*0.15:.0f} & {n*0.2:.0f} \\\\")
E = S["eff"]
model_rows = [f"{NAME[m]} & {E[m]['params']/1e6:.2f}M & {(f"{E[m]['trainable']:,}" if E[m]['trainable'] < 1e5 else f"{E[m]['trainable']/1e6:.2f}M")} & {E[m]['mb']:.1f} & {E[m]['cpu_ms']:.1f} \\\\" for m in M]

best_acc = max(M, key=lambda m: S[m]["acc"][0])
main_rows = []
for m in M:
    s = S[m]
    errs = sum(S["oof"][m]["cm"][i][j] for i in range(3) for j in range(3) if i != j)
    cells = [NAME[m], pm(s["acc"]), pm(s["macro_f1"]), pm(s["bal_acc"])]
    cells += [f"{100*s['per_class'][c]['f1-score']:.1f}" for c in C]
    cells += [str(errs), f"{s['epochs'][0]:.0f}", f"{s['train_s'][0]:.0f}"]
    if m == best_acc:
        cells[1] = f"\\textbf{{{cells[1]}}}"
    main_rows.append(" & ".join(cells) + " \\\\")
TAB_MAIN = r"""\begin{table*}[t]
\centering
\caption{Five-Fold Cross-Validation Results (Mean$\pm$Std over Folds, \%%). Errors: Misclassified Images out of %s (Out-of-Fold). Epochs and Training Time per Fold on a T4 GPU.}
\label{tab:main}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccc ccc rrr@{}}
\toprule
 & & & & \multicolumn{3}{c}{F1 per class} & & & \\
\cmidrule(lr){5-7}
Model & Accuracy & Macro-F1 & Bal.\ acc. & Early & Late & Healthy & Errors & Epochs & Train (s)\\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}""" % (f"{n:,}", "\n".join(main_rows))


def p_fmt(p):
    if p < 1e-4:
        return "$<10^{-4}$"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.4f}"


SHORT = {"compact_cnn": "CNN", "mobilenetv2_frz": "MNv2-frz", "mobilenetv2_ft": "MNv2-FT",
         "efficientnetb0_ft": "EffB0-FT", "resnet50_ft": "R50-FT"}
mc_rows = []
for k, (p, q, n01, n10) in S["mcnemar_holm"].items():
    a, b = k.split(" vs ")
    mc_rows.append(f"{SHORT[a]} vs {SHORT[b]} & {n01} & {n10} & {p_fmt(q)} \\\\")
TAB_MC = r"""\begin{table}[t]
\centering
\caption{Pairwise McNemar Tests on Out-of-Fold Predictions. $n_{01}$: Images Only the First Model Gets Right; $n_{10}$: Only the Second. Friedman Test on Fold Accuracies: $p=%s$.}
\label{tab:mcnemar}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lrrc@{}}
\toprule
Comparison & $n_{01}$ & $n_{10}$ & $p_{\mathrm{Holm}}$\\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}""" % (p_fmt(S["friedman_p"]), "\n".join(mc_rows))


def cm_block(m):
    cm = S["oof"][m]["cm"]
    rows = [f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{NAME[m]}}}}}\\\\"]
    for i, cn in enumerate(CN):
        rows.append(f"\\quad {cn} & " + " & ".join(f"\\textbf{{{v}}}" if i == j else str(v) for j, v in enumerate(cm[i])) + " \\\\")
    return "\n".join(rows)


TAB_CM = r"""\begin{table}[t]
\centering
\caption{Out-of-Fold Confusion Matrices (Rows: True Class; Columns: Predicted)}
\label{tab:cm}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccc@{}}
\toprule
True $\backslash$ Pred. & Early & Late & Healthy\\
\midrule
%s
\midrule
%s
\bottomrule
\end{tabular}
\end{table}""" % (cm_block("compact_cnn"), cm_block(best_acc))

rob_rows = []
for m in M:
    cor = S[m]["corrupt"]
    vals = [S[m]["acc"][0]] + [cor[k][0] for k in CORR]
    mean_c = sum(cor[k][0] for k in CORR) / len(CORR)
    rob_rows.append(f"{SHORT[m]} & " + " & ".join(f"{100*v:.1f}" for v in vals) + f" & \\textbf{{{100*mean_c:.1f}}} \\\\")
TAB_ROB = r"""\begin{table}[t]
\centering
\caption{Accuracy (\%%) under Synthetic Corruptions of the Test Folds (Mean over Five Folds; Training on Clean Images Only). CNN: Compact CNN; MNv2: MobileNetV2; EffB0: EfficientNet-B0; R50: ResNet-50; frz: Frozen; FT: Fine-Tuned.}
\label{tab:robust}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}l ccccccc c@{}}
\toprule
Model & Clean & %s & Mean\\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}""" % (" & ".join(CORRN), "\n".join(rob_rows))

LC = S["lc"]
fracs = sorted({float(k.split("|")[1]) for k in LC})
lc_plots = []
for m, st in (("compact_cnn", "dashed, mark=o"), ("mobilenetv2_ft", "solid, mark=square*")):
    pts = [(int(round(100 * f)), LC[f"{m}|{f}"][0], LC[f"{m}|{f}"][1]) for f in fracs] + [(100, S[m]["acc"][0], S[m]["acc"][1])]
    lc_plots.append(f"\\addplot[black, thick, {st}, error bars/.cd, y dir=both, y explicit] coordinates {{"
                    + " ".join(f"({x},{100*a:.2f}) +- (0,{100*s:.2f})" for x, a, s in pts) + f"}};\n\\addlegendentry{{{NAME[m]}}}")
FIG_LC = r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\linewidth, height=4.6cm, xlabel={Training data used (\%% of each training fold)}, ylabel={Test accuracy (\%%)},
  xtick={10,25,50,100}, xmin=5, xmax=105, legend style={font=\scriptsize, at={(0.98,0.04)}, anchor=south east},
  tick label style={font=\footnotesize}, label style={font=\footnotesize}, grid=major, grid style={gray!20}]
%s
\end{axis}
\end{tikzpicture}
\caption{Learning curves (mean $\pm$ std over five folds). 100\%% is the full training fold of about %s images, 15\%% of which are held out for early stopping.}
\label{fig:lc}
\end{figure}""" % ("\n".join(lc_plots), f"{n*0.8:,.0f}")

out = tpl
for k, v in text.items():
    out = out.replace(f"__{k}__", v)
rep = {"TAB_MAIN": TAB_MAIN, "TAB_MC": TAB_MC, "TAB_CM": TAB_CM, "TAB_ROB": TAB_ROB, "FIG_LC": FIG_LC,
       "DATAROWS": "\n".join(data_rows), "MODELROWS": "\n".join(model_rows),
       "NEB": f"{counts[0]:,}", "NLB": f"{counts[1]:,}", "NH": f"{counts[2]:,}", "HPCT": f"{100*counts[2]/n:.0f}"}
for k, v in rep.items():
    out = out.replace(f"__{k}__", v)
left = [l for l in out.split("\n") if "__" in l.replace("\\_\\_", "").replace("Potato___", "")]
assert not left, left[:3]
open(sys.argv[4], "w").write(out)
print("ok", len(out))
