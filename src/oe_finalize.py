"""Rebuild the final LaTeX report, Nature-inspired talk and submission checks.

Needs the complete reproduction archive (frozen evaluation, logs, weights),
Python requirements-final.txt, pdfLaTeX (latex-extra), and LibreOffice Impress.
"""
import subprocess,sys,json,shutil
from pathlib import Path

def main():
    for exe in ['pdflatex','libreoffice']:
        if not shutil.which(exe):raise RuntimeError('Install '+exe+' first; see README_OE_FINAL.md')
    log=Path('runs/oe_scratch/logs/final_focused_tests.log');log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as f:subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_oe*.py','-v'],stdout=f,stderr=subprocess.STDOUT,check=True)
    for name in ['oe_verify_scores','oe_bootstrap','oe_publication_figures','oe_latex','oe_presentation']:
        subprocess.run([sys.executable,'-m','src.'+name],check=True)
    out=Path('deliverables/oe_final')
    subprocess.run(['libreoffice','-env:UserInstallation=file:///tmp/oe_lo_rebuild','--headless','--convert-to','pdf','--outdir',str(out),str(out/'Final_Presentation_OE.pptx')],check=True)
    subprocess.run([sys.executable,'-m','src.oe_delivery_review'],check=True)
if __name__=='__main__':main()
