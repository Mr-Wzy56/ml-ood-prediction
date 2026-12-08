"""Generate editable booktabs tables and a two-page PDF from LaTeX."""
import json,shutil,subprocess
from pathlib import Path
D=Path('deliverables/oe_final');L=D/'latex';R=Path('runs/oe_scratch')
PREAMBLE=r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=17mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{mathptmx,amsmath,amssymb,booktabs,graphicx,microtype}
\usepackage[font=small,labelfont=bf,hypcap=false]{caption}
\usepackage[colorlinks=true,urlcolor=blue,citecolor=black,linkcolor=black]{hyperref}
\usepackage{titlesec}
\titleformat{\section}{\sffamily\bfseries\normalsize}{\thesection}{.5em}{}
\titlespacing*{\section}{0pt}{8pt}{4pt}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}
\setlength{\textfloatsep}{8pt}\setlength{\intextsep}{6pt}
\pagestyle{plain}
\newcommand{\MSP}{\operatorname{MSP}}
\begin{document}
'''
def esc(s):
    return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
def compile_tex(name):
    build=L/'build';build.mkdir(exist_ok=True)
    for _ in range(2):
        result=subprocess.run(['pdflatex','-halt-on-error','-interaction=nonstopmode','-output-directory=build',name+'.tex'],cwd=L,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (build/(name+'_console.log')).write_text(result.stdout)
        if result.returncode:raise RuntimeError(result.stdout[-3000:])
    return build/(name+'.pdf')
def main():
    (L/'tables').mkdir(parents=True,exist_ok=True);(L/'figures').mkdir(exist_ok=True)
    for name in ['score_distributions.pdf','umap_id.pdf']:shutil.copy2(D/'figures'/name,L/'figures'/name)
    ev=json.load(open(R/'evaluation_summary.json'));lock=json.load(open(R/'selection_lock.json'));boot=json.load(open(D/'evidence/bootstrap_results.json'));repo=json.load(open(R/'repository.json'))['report_url']
    table=[r'\begin{tabular}{llrrrrr}',r'\toprule',r'& & ID & \multicolumn{2}{c}{SVHN} & \multicolumn{2}{c}{DTD} \\',r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',r'Task & Model & Acc. (\%) & AUROC $\uparrow$ & FPR95 $\downarrow$ & AUROC $\uparrow$ & FPR95 $\downarrow$ \\',r'\midrule']
    for task in ['cifar10','cifar100']:
        for n in ['baseline','oe']:
            v=ev[task][n];cells=[task.upper().replace('CIFAR','CIFAR-'),'CE' if n=='baseline' else 'Joint OE',f"{v['id_raw']['accuracy']*100:.2f}"]
            for ds in ['svhn','dtd']:
                m=v['ood'][ds]['msp'];values=[f"{m['auroc_ood_positive']:.4f}",f"{m['fpr95_paper']:.4f}"]
                cells.extend([r'\textbf{'+x+'}' for x in values] if n=='oe' else values)
            table.append(' & '.join(cells)+r' \\')
        if task=='cifar10':table.append(r'\addlinespace')
    table.extend([r'\bottomrule',r'\end{tabular}']);(L/'tables/main_results.tex').write_text('\n'.join(table)+'\n')
    bt=[r'\begin{tabular}{llrr}',r'\toprule',r'ID task & OOD & $\Delta$AUROC & Paired bootstrap 95\% interval \\',r'\midrule']
    for v in boot['auroc']:bt.append(f"{v['task'].upper()} & {v['ood'].upper()} & {v['change']:+.4f} & [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"+r' \\')
    bt.extend([r'\bottomrule',r'\end{tabular}']);(L/'tables/bootstrap.tex').write_text('\n'.join(bt)+'\n')
    wt=[r'\begin{tabular}{llrrl}',r'\toprule',r'Task & Configuration & Best ID dev (\%) & Selected epoch & Gate \\',r'\midrule']
    for task in ['cifar10','cifar100']:
        ce=json.load(open(R/f'{task}-ce/completed.json'));wt.append(f"{task.upper()} & CE & {100*ce['best_dev_accuracy']:.2f} & {ce['best_epoch']} & Reference"+r' \\')
        for p in sorted(R.glob(task+'-oe_w*/completed.json')):
            c=json.load(open(p));key=p.parent;selected=key==Path(lock['selected'][task]['checkpoint']).parent;eligible=c['best_dev_accuracy']>=ce['best_dev_accuracy']-.01
            e=str(lock['selected'][task]['epoch']) if selected else '--'
            wt.append(f"{task.upper()} & OE $\\lambda={c['config']['weight']}$ & {100*c['best_dev_accuracy']:.2f} & {e} & "+('Selected' if selected else 'Fails 1 pp constraint' if not eligible else 'Eligible')+r' \\')
    wt.extend([r'\bottomrule',r'\end{tabular}']);(L/'tables/weight_validation.tex').write_text('\n'.join(wt)+'\n')
    main=PREAMBLE+r'''
{\sffamily\bfseries\Large Teaching a classifier to reject unknown images\par}
{\sffamily\large Joint Outlier Exposure on CIFAR-10 and CIFAR-100\par}
\vspace{3pt}
Zhiyang Wang, Yinfan Chen and Ziyang Xu\hfill Final course project
\vspace{3pt}

\textbf{Abstract.} We study whether a classifier can reject unfamiliar images while preserving classification performance. Joint Outlier Exposure (OE) improves both AUROC and FPR95 on four CIFAR--OOD benchmark pairs, using the same maximum softmax probability (MSP) score as a converged cross-entropy (CE) baseline. ID test accuracy decreases by 0.35 and 1.03 percentage points. This is an adaptation of an existing method, evaluated with one training seed.

\section{Problem and method}
A standard classifier assigns every input to a known class, including images outside its training distribution. We add a rejection decision based on confidence. For $K$ classes, we use the OE objective~\cite{oe}:
\begin{equation}
\mathcal{L}=\underbrace{\mathbb{E}_{(x,y)\sim D_{\rm ID}}[-\log p_\theta(y|x)]}_{\text{classify known images}}
+\lambda\underbrace{\mathbb{E}_{u\sim D_{\rm aux}}\left[-\frac{1}{K}\sum_{k=1}^K\log p_\theta(k|u)\right]}_{\text{reduce confidence on auxiliary outliers}}.
\end{equation}
Both terms are active from the first batch and throughout every epoch. ID and auxiliary examples share one forward pass. The uniform target applies only to auxiliary images; ID images retain their class labels. Joint training from random initialization was also studied in the original paper's Appendix C. We use a different backbone and auxiliary pool, so we do not claim its exact numerical reproduction.

\section{Experimental setup and fair comparison}
We train separate CIFAR-adapted ResNet-18 models for CIFAR-10 and CIFAR-100. Each official training set is split into 45,000 training, 3,000 development and 2,000 calibration images. All 10,000 official ID test images are evaluated. OOD tests are SVHN (26,032) and DTD (1,880). The author-provided cleaned 300K auxiliary pool retains 299,963 images after removing 37 exact duplicates against CIFAR and auxiliary-validation images. Class-held-out Tiny ImageNet provides auxiliary validation: 17,500 / 16,000 images for the two tasks. Exact deduplication does not establish semantic disjointness.

CE and OE share seed 42, initial parameters, ID batches/augmentations and optimization settings. We use SGD (initial LR 0.1, momentum 0.9, Nesterov, weight decay $5\times10^{-4}$), ID/auxiliary batches 128/256, random crop/flip and mixed precision. A 100-epoch cosine schedule is followed by 20 minimum-LR epochs; all final runs pass a declared training-loss/development plateau check at epoch 120. This is an operational convergence test, not a global-optimum guarantee.

For both methods, $\MSP(x)=\max_k p_\theta(k|x)$; low scores indicate OOD~\cite{msp}. CE checkpoints maximize ID development accuracy. OE maximizes auxiliary-validation MSP AUROC subject to development accuracy falling by at most 1 percentage point relative to CE. The frozen choices are $\lambda=0.5$, epoch 80 for CIFAR-10 and $\lambda=0.02$, epoch 120 for CIFAR-100. Each task uses one checkpoint for both OOD tests. The 2,000-image calibration split sets a threshold targeting 95\% ID coverage for the demo. Main FPR95 instead follows OE Section 4.1: ID false alarms at approximately 95\% OOD recall; it is a different operating point.

\begin{table}[h!]
\centering\small
\caption{Final full-test results. Every main comparison uses MSP. AUROC/FPR95 are fractions, while ID accuracy is a percentage. Bold denotes better OOD results within each task.}
\input{tables/main_results.tex}
\end{table}

\section{Results}
OE improves AUROC and lowers FPR95 in all four comparisons (Table 1). CIFAR-10/DTD AUROC increases from 0.9029 to 0.9881; CIFAR-100/SVHN increases from 0.8238 to 0.9413. ID accuracy falls from 94.57\% to 94.22\%, and from 76.69\% to 75.66\%. The development constraint does not guarantee an identical test cost. A frozen-model paired bootstrap supports positive AUROC gains under image resampling; it does not measure training-seed variability (supplement).
\newpage
\section{Visual evidence and demonstration}
\begin{center}
\includegraphics[width=.82\linewidth]{figures/score_distributions.pdf}
\captionof{figure}{\textbf{Known/unknown confidence.} The same 70 MSP bins, score range and ID/SVHN/DTD colors are used throughout. OE shifts OOD scores lower while many ID scores remain high. CIFAR-100 still shows appreciable overlap; rejection is not perfect.}
\end{center}
\vspace{-3pt}
\begin{center}
\includegraphics[width=.78\linewidth]{figures/umap_id.pdf}
\captionof{figure}{\textbf{ID class structure.} All 10,000 CIFAR-10 test images, 512-dimensional classifier-input features and the original unsupervised UMAP fits are retained. True classes only supply colors. Layouts are independent; cluster positions and distances cannot establish detection improvement.}
\end{center}
\vspace{-3pt}
The presentation begins with an accepted known-class image and a rejected SVHN image. These are deterministically selected illustrative examples (first accepted-correct ID / first rejected OOD); saved indices, scores and calibration threshold make the selection explicit. Aggregate claims use complete test sets, not these examples.

\section{Difficulties, solutions and lessons}
Our earlier short Energy experiments were inconsistent. We found an inline-comment parsing bug in auxiliary exclusions, corrected it and verified the data counts. We then replaced the short reference with a converged CE baseline. Large OE weights harmed CIFAR-100 classification, motivating validation-guided weight selection and an explicit accuracy constraint. We learned to check data and convergence, compare identical scores, and report detection gains together with classification cost. 

\section{Scope and reproducibility}
The final comparison uses one seed, two OOD benchmarks and a course-scale backbone/data setup. Historical test results had already been observed, so the results remain exploratory and do not guarantee detection of arbitrary unknown inputs. Code, fixed splits, selection locks, failed configurations and CPU-checkable score evidence are available at \url{REPO_URL}. The full local archive additionally contains selected weights and raw logits; datasets are downloaded separately.

{\footnotesize
\begin{thebibliography}{2}\setlength{\itemsep}{0pt}
\bibitem{oe} D. Hendrycks, M. Mazeika and T. Dietterich. Deep Anomaly Detection with Outlier Exposure. ICLR (2019). \href{https://arxiv.org/abs/1812.04606}{arXiv:1812.04606}.
\bibitem{msp} D. Hendrycks and K. Gimpel. A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. ICLR (2017).
\end{thebibliography}}
\end{document}
'''
    et=[r'\begin{tabular}{llrrrr}',r'\toprule',r'Task & Model & SVHN AUROC & FPR95 & DTD AUROC & FPR95 \\',r'\midrule']
    for task in ['cifar10','cifar100']:
        for name in ['baseline','oe']:
            v=ev[task][name];cells=[task.upper(),'CE' if name=='baseline' else 'Joint OE']
            for ds in ['svhn','dtd']:cells.extend([f"{v['ood'][ds]['energy']['auroc_ood_positive']:.4f}",f"{v['ood'][ds]['energy']['fpr95_paper']:.4f}"])
            et.append(' & '.join(cells)+r' \\')
    et.extend([r'\bottomrule',r'\end{tabular}']);(L/'tables/paired_energy.tex').write_text('\n'.join(et)+'\n')
    (L/'main.tex').write_text(main.replace('REPO_URL',repo))
    supplement=PREAMBLE+r'''
{\sffamily\bfseries\Large Supplement: validation and result checks\par}
\textit{Supporting evidence; the submission report is main.pdf (two pages).}
\section{Weight selection uses validation, not per-test tuning}
All fixed-weight joint runs use the same protocol and reach the operational plateau. The gate is best CE development accuracy minus 1 percentage point: 94.33\% / 75.97\%. Among eligible checkpoints, auxiliary-validation MSP AUROC determines the winner. A run's best ID epoch can differ from its selected detection checkpoint. For example, C10 OE has best dev 95.13\%, while its chosen epoch 80 has dev 94.70\%. C100's chosen epoch 120 has dev 76.00\%. These choices were locked before the revised test evaluations. All historical test exposure is disclosed.
\begin{center}\small\input{tables/weight_validation.tex}\end{center}
The larger C100 OE weights fail the predeclared classification-cost gate. Lowering the weight is a simple validation-guided adaptation of OE, not a new method. Reference fine-tunes and failed BN recalibration are also retained in experiment records; neither is used for the main result.
\section{Paired image-bootstrap check}
We draw 1,000 stratified bootstrap samples separately within ID and OOD test images. The same sampled indices are applied to CE and OE, and the 2.5/97.5 percentiles give an interval for $\Delta$AUROC = OE $-$ CE. The checkpoint, score and primary conclusions are frozen; this does not select a new model.
\begin{center}\small\input{tables/bootstrap.tex}\end{center}
All four intervals are positive. This supports stability to the sampling of images in these fixed datasets, conditional on the trained models. It does not measure training-seed variance, eliminate historical benchmark reuse, or justify universal OOD claims.
\section{Final-presentation requirements}
The six main slides cover the complete project, including the original difficulty, the data correction, converged training, the OE objective, full-test results, demonstration, MSP distributions, ID UMAP, difficulties/solutions and lessons. The timed English script targets five minutes (permitted range 4--6); backup slides are excluded from that timing. main.pdf is checked to contain exactly two pages. The repository link, fixed splits, source, dependencies and CPU verification command are supplied. The complete archive includes four selected checkpoints and raw predictions, with a SHA256 manifest.
\section{Do further experiments need to be added?}
No further training is necessary for the stated course deliverable: both tasks have a converged reference, matched joint OE, paired scoring, full-test evaluation and reproducible evidence. Multiple independent training seeds and additional unseen OOD domains would be the most useful future work if stronger robustness claims were required. We retain these limitations rather than adding methods or tuning on the observed final tests. The course deadline and actual speaking duration still need to be respected by the team; the artifacts alone cannot certify either.
\end{document}
'''
    (L/'supplement.tex').write_text(supplement)
    (L/'README.md').write_text('''# Editable LaTeX report\n\n`main.tex` is the canonical two-page submission report. Tables are editable `booktabs` sources in `tables/`; figures are vector PDF. `supplement.tex` is separate supporting evidence, not part of the two-page submission.\n\nCompile locally or upload this entire folder to Overleaf (pdfLaTeX):\n\n```sh\nmkdir -p build\npdflatex -halt-on-error -output-directory=build main.tex\npdflatex -halt-on-error -output-directory=build main.tex\npdflatex -halt-on-error -output-directory=build supplement.tex\n```\n\nRequired TeX packages: geometry, fontenc, mathptmx, amsmath, amssymb, booktabs, graphicx, microtype, caption, hyperref, titlesec (TeX Live latex-base/latex-recommended/latex-extra). No private fonts, bibliography service or shell escape is needed. Tables are generated from frozen evaluation/validation JSON; edit source text normally or rerun `python -m src.oe_latex` from the project root.\n''')
    for name,dest in [('main','Final_Report_OE.pdf'),('supplement','Supplement_OE.pdf')]:shutil.copy2(compile_tex(name),D/dest)
    logs=D/'evidence/latex_logs';logs.mkdir(parents=True,exist_ok=True)
    for name in ['main','supplement']:shutil.copy2(L/f'build/{name}.log',logs/f'{name}.log')
    import pymupdf
    pages=len(pymupdf.open(D/'Final_Report_OE.pdf'));print('LaTeX submission pages:',pages)
    assert pages==2,'Adjust report layout before release'
if __name__=='__main__':main()
