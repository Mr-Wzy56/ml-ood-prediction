"""Verify published OOD numbers on CPU; only numpy and scikit-learn are required."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from src.metrics import detection_metrics
from src.oe_metrics import paper_metrics

def main():
 p=argparse.ArgumentParser();p.add_argument('--folder',default='deliverables/oe_final/evidence/scores');args=p.parse_args();root=Path(args.folder)
 if not root.exists() and args.folder=='deliverables/oe_final/evidence/scores':root=Path('reports/final/evidence/scores')
 expected=json.load(open(root/'expected.json'));assert expected['main_score']=='msp';count=0
 for task,models in expected['models'].items():
  for name,info in models.items():
   file=root/info['score_file'];assert hashlib.sha256(file.read_bytes()).hexdigest()==info['score_sha256'];a=np.load(file)
   assert abs(float(a['id_correct'].mean())-info['accuracy'])<1e-12
   for method in ['msp','energy']:
    for dataset in ['svhn','dtd']:
     result=detection_metrics(a['id_'+method],a[dataset+'_'+method])
     for key,value in result.items():assert abs(value-info['ood'][dataset][method][key])<1e-12;count+=1
     pm=paper_metrics(a['id_'+method],a[dataset+'_'+method])
     for key,value in pm.items():assert abs(value-info['ood'][dataset][method][key])<1e-12;count+=1
 print(json.dumps(dict(status='PASS',metric_checks=count,selection_score='MSP (original locked selection rule)',verified_scores=['msp','energy'],comparison='CE versus OE within each score only',gpu_required=False,datasets_required=False),indent=2))
if __name__=='__main__':main()
