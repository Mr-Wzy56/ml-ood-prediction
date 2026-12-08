"""Rebuild the final LaTeX report, Nature-inspired talk and submission checks.

Needs the complete reproduction archive (frozen evaluation, logs, weights),
Python requirements-final.txt, pdfLaTeX (latex-extra), and LibreOffice Impress.
"""
import subprocess,sys,json,shutil
from pathlib import Path

def main():
    for exe in ['pdflatex','libreoffice']:
        if not shutil.which(exe):raise RuntimeError('Install '+exe+' first; see README_OE_FINAL.md')
    for name in ['oe_verify_scores','oe_bootstrap','oe_publication_figures','oe_latex','oe_presentation']:
        subprocess.run([sys.executable,'-m','src.'+name],check=True)
    out=Path('deliverables/oe_final')
    subprocess.run(['libreoffice','-env:UserInstallation=file:///tmp/oe_lo_rebuild','--headless','--convert-to','pdf','--outdir',str(out),str(out/'Final_Presentation_OE.pptx')],check=True)
    subprocess.run([sys.executable,'-m','src.oe_delivery_review'],check=True)
if __name__=='__main__':main()
