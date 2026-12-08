# Editable LaTeX report

`main.tex` is the canonical two-page submission report. Tables are editable `booktabs` sources in `tables/`; figures are vector PDF. `supplement.tex` is separate supporting evidence, not part of the two-page submission.

Compile locally or upload this entire folder to Overleaf (pdfLaTeX):

```sh
mkdir -p build
pdflatex -halt-on-error -output-directory=build main.tex
pdflatex -halt-on-error -output-directory=build main.tex
pdflatex -halt-on-error -output-directory=build supplement.tex
```

Required TeX packages: geometry, fontenc, mathptmx, amsmath, amssymb, booktabs, graphicx, microtype, caption, hyperref, titlesec (TeX Live latex-base/latex-recommended/latex-extra). No private fonts, bibliography service or shell escape is needed. Tables are generated from frozen evaluation/validation JSON; edit source text normally or rerun `python -m src.oe_latex` from the project root.
