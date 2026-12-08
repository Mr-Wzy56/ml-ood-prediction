"""Package the focused OE course report and selected reproducibility artifacts."""
from pathlib import Path
import json,zipfile
from src.pre3_common import sha256,write_json

def pack(path,files):
 files=sorted(set(p for p in files if p.is_file() and '__pycache__' not in p.parts))
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  manifest={}
  for p in files:z.write(p,str(p));manifest[str(p)]=sha256(p)
  z.writestr('SHA256_MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
 with zipfile.ZipFile(path) as z:assert z.testzip() is None
 return dict(path=str(path),bytes=path.stat().st_size,sha256=sha256(path),files=len(files))
def source_files():
 names=['__init__.py','model.py','data.py','metrics.py','pre3_common.py','pre3_evaluate.py','id_converge.py','oe_paper_finetune.py','oe_revision_prepare.py','oe_export_scores.py','oe_verify_scores.py','oe_metrics.py','oe_convergence_plot.py','oe_best_id_aux.py','oe_presentation.py','prepare_data.py','download_datasets.py','oe_bootstrap.py','oe_publication_figures.py','oe_latex.py','oe_delivery_review.py','oe_finalize.py','oe_fetch_data.py']
 files=[Path('src')/n for n in names]+list(Path('src').glob('oe_scratch*.py'))+list(Path('tests').glob('test_oe*.py'))
 files+=list(Path('.').glob('requirements*.txt'))+[Path(n) for n in ['README.md','README_OE_FINAL.md','README_STARTER.md','README_PRE3.md','START_HERE.md']]+list(Path('data').glob('tinyimagenet_exclude*.txt'))+list(Path('runs/pre3/splits').glob('*.json'))+[Path('data/_parquet/tiny_wnids.json'),Path('references/oe_original/data_sources.json')]
 return sorted(set(p for p in files if p.is_file()))

def material_files():
 return [p for p in Path('deliverables/oe_final').rglob('*') if p.is_file() and 'build' not in p.parts and '__pycache__' not in p.parts]

def main():
 r=Path('runs/oe_scratch');d=Path('deliverables');review=json.load(open(r/'final_review.json'));assert review['status']=='PASS' and review['report_pages']==2
 materials=material_files();source=source_files();evidence=[]
 lock=json.load(open(r/'selection_lock.json'));chosen={str(Path(v['checkpoint'])) for v in lock['selected'].values()}|{str(Path(v['baseline'])) for v in lock['selected'].values()}
 for p in r.rglob('*'):
  if not p.is_file():continue
  if p.suffix=='.pt' and str(p) not in chosen:continue
  evidence.append(p)
 evidence+=[Path('runs/oe_revision/300k_audit.json'),Path('runs/oe_revision/300k_keep.npy')]+[p for p in Path('references/oe_original').glob('*') if p.suffix!='.pdf']
 result=pack(d/'final_oe_complete.zip',materials+source+evidence)
 write_json(d/'final_oe_complete_manifest.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
