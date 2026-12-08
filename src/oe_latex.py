"""Generate editable booktabs tables and a two-page PDF from LaTeX."""
import json,shutil,subprocess,hashlib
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
    def result_table(scores):
        table=[r'\begin{tabular}{llrrrrr}',r'\toprule',r'& & ID & \multicolumn{2}{c}{SVHN} & \multicolumn{2}{c}{DTD} \\',r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}',r'Task & Model & Acc. (\%) & AUROC $\uparrow$ & FPR95 $\downarrow$ & AUROC $\uparrow$ & FPR95 $\downarrow$ \\',r'\midrule']
        for score in scores:
            table.append(r'\multicolumn{7}{l}{\textbf{'+('MSP' if score=='msp' else 'Energy confidence ($-E$, $T=1$)')+r'}} \\')
            for task in ['cifar10','cifar100']:
                for n in ['baseline','oe']:
                    v=ev[task][n];cells=[task.upper().replace('CIFAR','CIFAR-'),'CE' if n=='baseline' else 'Joint OE',f"{v['id_raw']['accuracy']*100:.2f}"]
                    for ds in ['svhn','dtd']:
                        m=v['ood'][ds][score];values=[f"{m['auroc_ood_positive']:.4f}",f"{m['fpr95_paper']:.4f}"]
                        cells.extend([r'\textbf{'+x+'}' for x in values] if n=='oe' else values)
                    table.append(' & '.join(cells)+r' \\')
                if task=='cifar10':table.append(r'\addlinespace')
            if score!=scores[-1]:table.append(r'\midrule')
        table.extend([r'\bottomrule',r'\end{tabular}']);return '\n'.join(table)+'\n'
    (L/'tables/main_results.tex').write_text(result_table(['msp','energy']))
    (L/'tables/paired_msp.tex').write_text(result_table(['msp']))
    (L/'tables/paired_energy.tex').write_text(result_table(['energy']))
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

\textbf{Abstract.} We study whether a classifier can reject unfamiliar images while preserving classification performance. Joint Outlier Exposure (OE) improves both AUROC and FPR95 on four CIFAR--OOD benchmark pairs, when CE and OE are compared with the same score: maximum softmax probability (MSP), or Energy confidence. ID test accuracy decreases by 0.35 and 1.03 percentage points. This is an adaptation of an existing method, evaluated with one training seed.

\section{Problem and method}
We add confidence-based rejection to a classifier. For $K$ classes, OE~\cite{oe} combines labelled ID classification with a uniform target on auxiliary outliers:
\begin{equation}
\mathcal{L}=\underbrace{\mathbb{E}_{(x,y)\sim D_{\rm ID}}[-\log p_\theta(y|x)]}_{\text{classify known images}}
+\lambda\underbrace{\mathbb{E}_{u\sim D_{\rm aux}}\left[-\frac{1}{K}\sum_{k=1}^K\log p_\theta(k|u)\right]}_{\text{reduce confidence on auxiliary outliers}}.
\end{equation}
Both terms are active from the first batch of every epoch, with a shared forward pass. This follows the joint-training setting in the original paper's Appendix C, adapted to our backbone/data rather than its exact numerical setup.

\section{Experimental setup and fair comparison}
Separate CIFAR-adapted ResNet-18 models use CIFAR-10 / CIFAR-100 splits of 45,000 train, 3,000 development and 2,000 calibration images, with all 10,000 ID test images evaluated. OOD tests are SVHN (26,032) and DTD (1,880). The author-provided 300K auxiliary pool retains 299,963 images after removing 37 exact CIFAR/auxiliary-validation duplicates. Tiny ImageNet supplies held-out auxiliary validation (17,500 / 16,000). Deduplication does not prove semantic disjointness.

CE/OE share seed 42, initialization, ID batches and crop/flip augmentation. SGD uses LR 0.1, momentum 0.9, Nesterov and weight decay $5\times10^{-4}$; ID/auxiliary batches are 128/256. All final runs pass the declared training/development plateau check after 100 cosine-schedule epochs and 20 minimum-LR epochs. This is operational convergence, not proof of a global optimum.

For both methods we report $\MSP(x)=\max_k p_\theta(k|x)$~\cite{msp} and Energy confidence~\cite{energy} $-E(x)=\log\sum_k e^{z_k(x)}$ ($T=1$), where $z_k$ are logits. Both scores increase toward ID; compare CE/OE only within the same score block. CE maximizes ID development accuracy. OE maximizes auxiliary-validation MSP AUROC, with development accuracy at most 1 percentage point below CE. Frozen choices are $\lambda=0.5$, epoch 80 for CIFAR-10 and $\lambda=0.02$, epoch 120 for CIFAR-100. Each task uses one checkpoint for both OOD tests and both scores. Calibration targets 95\% ID coverage for the demo. Main FPR95 instead follows OE Section 4.1: ID false alarms at approximately 95\% OOD recall (a different operating point).

\begin{table}[h!]
\centering\small
\caption{Full-test results, grouped by score. Compare CE/OE within each score and task only. AUROC/FPR95 are fractions; ID accuracy is a percentage. Bold denotes better OOD results within that group.}
\input{tables/main_results.tex}
\end{table}

\section{Results}
OE improves AUROC and lowers FPR95 within both scoring rules (Table 1). For MSP, CIFAR-10/DTD AUROC rises from 0.9029 to 0.9881; for Energy, CIFAR-100/SVHN rises from 0.8617 to 0.9527. These are separate same-score comparisons. ID accuracy falls from 94.57\% to 94.22\%, and from 76.69\% to 75.66\%. The development constraint does not guarantee an identical test cost. The supplementary bootstrap checks MSP image-sampling uncertainty, not training-seed variability.
\newpage
\section{Visual evidence and demonstration}
\begin{center}
\includegraphics[width=.82\linewidth]{figures/score_distributions.pdf}
\captionof{figure}{\textbf{Known/unknown confidence.} The same 70 MSP bins, score range and ID/SVHN/DTD colors are used throughout. OE shifts OOD scores lower while many ID scores remain high. CIFAR-100 still shows appreciable overlap; rejection is not perfect.}
\end{center}
\vspace{-3pt}
\begin{center}
\includegraphics[width=.78\linewidth]{figures/umap_id.pdf}
\captionof{figure}{\textbf{ID class structure.} All 10,000 CIFAR-10 ID test images and original unsupervised UMAP coordinates are retained. Labels only provide colors. Independent layouts and cluster distances cannot establish OOD improvement.}
\end{center}
\vspace{-3pt}
The presentation includes a known-image accept / SVHN-reject demo (first accepted-correct ID / first rejected OOD; indices and threshold saved). Its UMAP uses all 10,000 CIFAR-10 ID images and 512-D features: labels color points only; independent layouts do not establish OOD performance.

\section{Difficulties, solutions and lessons}
Early short Energy runs were inconsistent. We fixed an inline-comment bug in auxiliary exclusions, verified counts, and trained a converged CE reference. Large OE weights hurt CIFAR-100 classification, so validation guided the weight and accuracy constraint. We learned to check data and convergence, compare the same score, and report classification cost. 

\section{Scope and reproducibility}
This one-seed study uses two historical OOD benchmarks and our course-scale setup. It is exploratory, without a guarantee on arbitrary unknown inputs. Code, splits and score evidence are at \url{REPO_URL}. The archive includes selected weights and raw logits; datasets are downloaded separately.

{\footnotesize
\begin{thebibliography}{3}\setlength{\itemsep}{0pt}
\bibitem{oe} D. Hendrycks, M. Mazeika and T. Dietterich. Deep Anomaly Detection with Outlier Exposure. ICLR (2019). \href{https://arxiv.org/abs/1812.04606}{arXiv:1812.04606}.
\bibitem{msp} D. Hendrycks and K. Gimpel. A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. ICLR (2017).
\bibitem{energy} W. Liu, X. Wang, J. D. Owens and Y. Li. Energy-based Out-of-distribution Detection. NeurIPS (2020).
\end{thebibliography}}
\end{document}
'''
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
The six main slides cover the complete project, including the original difficulty, the data correction, converged training, the OE objective, full-test results, demonstration, MSP distributions (Energy remains in the main table only), ID UMAP, difficulties/solutions and lessons. The timed English script targets five minutes (permitted range 4--6); backup slides are excluded from that timing. main.pdf is checked to contain exactly two pages. The repository link, fixed splits, source, dependencies and CPU verification command are supplied. The complete archive includes four selected checkpoints and raw predictions, with a SHA256 manifest.
\section{Do further experiments need to be added?}
No further training is necessary for the stated course deliverable: both tasks have a converged reference, matched joint OE, paired scoring, full-test evaluation and reproducible evidence. Multiple independent training seeds and additional unseen OOD domains would be the most useful future work if stronger robustness claims were required. We retain these limitations rather than adding methods or tuning on the observed final tests. The course deadline and actual speaking duration still need to be respected by the team; the artifacts alone cannot certify either.
\end{document}
'''
    (L/'supplement.tex').write_text(supplement)
    (L/'README.md').write_text('''# Editable LaTeX report\n\n`main.tex` is the canonical two-page submission report. Tables are editable `booktabs` sources in `tables/`; figures are vector PDF. `supplement.tex` is separate supporting evidence, not part of the two-page submission.\n\nCompile locally or upload this entire folder to Overleaf (pdfLaTeX):\n\n```sh\nmkdir -p build\npdflatex -halt-on-error -output-directory=build main.tex\npdflatex -halt-on-error -output-directory=build main.tex\npdflatex -halt-on-error -output-directory=build supplement.tex\n```\n\nRequired TeX packages: geometry, fontenc, mathptmx, amsmath, amssymb, booktabs, graphicx, microtype, caption, hyperref, titlesec (TeX Live latex-base/latex-recommended/latex-extra). No private fonts, bibliography service or shell escape is needed. Tables are generated from frozen evaluation/validation JSON; edit source text normally or rerun `python -m src.oe_latex` from the project root.\n''')
    for name,dest in [('main','Final_Report_OE.pdf'),('supplement','Supplement_OE.pdf')]:shutil.copy2(compile_tex(name),D/dest)
    import pymupdf
    tabledir=D/'figures/tables';tabledir.mkdir(parents=True,exist_ok=True);provenance={}
    for name in ['main_results','paired_msp','paired_energy','weight_validation','bootstrap']:
        wrapper=r'\documentclass[11pt]{article}\usepackage[margin=12mm]{geometry}\usepackage[T1]{fontenc}\usepackage{mathptmx,amsmath,amssymb,booktabs}\pagestyle{empty}\begin{document}\small\input{tables/'+name+r'.tex}\end{document}'
        (L/('table_'+name+'.tex')).write_text(wrapper);sourcepdf=compile_tex('table_'+name)
        doc=pymupdf.open(sourcepdf);assert len(doc)==1;page=doc[0]
        boxes=[pymupdf.Rect(b[:4]) for b in page.get_text('blocks')]+[x['rect'] for x in page.get_drawings()]
        box=pymupdf.Rect(min(x.x0 for x in boxes)-5,min(x.y0 for x in boxes)-5,max(x.x1 for x in boxes)+5,max(x.y1 for x in boxes)+5)&page.rect
        page.set_cropbox(box);pdf=tabledir/(name+'.pdf');png=tabledir/(name+'.png');doc.save(pdf);page.get_pixmap(matrix=pymupdf.Matrix(6,6),alpha=False).save(png)
        digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
        provenance[name]=dict(source=str(L/'tables'/f'{name}.tex'),source_sha256=digest(L/'tables'/f'{name}.tex'),pdf=str(pdf),pdf_sha256=digest(pdf),png=str(png),png_sha256=digest(png),origin='pdfLaTeX typesetting -> PDF crop -> 432 dpi PNG; no image generation',text=page.get_text())
    (D/'evidence/table_rendering.json').write_text(json.dumps(provenance,indent=2))
    logs=D/'evidence/latex_logs';logs.mkdir(parents=True,exist_ok=True)
    for name in ['main','supplement']:shutil.copy2(L/f'build/{name}.log',logs/f'{name}.log')
    import pymupdf
    pages=len(pymupdf.open(D/'Final_Report_OE.pdf'));print('LaTeX submission pages:',pages)
    assert pages==2,'Adjust report layout before release'
if __name__=='__main__':main()
