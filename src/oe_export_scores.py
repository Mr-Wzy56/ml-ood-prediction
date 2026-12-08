"""Small score-only evidence for CPU-only verification without datasets or weights."""
import json
from pathlib import Path
import numpy as np
from src.pre3_common import score,write_json,sha256
R=Path('runs/oe_scratch')
def main():
 ev=json.load(open(R/'evaluation_summary.json'));dest=Path('deliverables/oe_final/evidence/scores');dest.mkdir(parents=True,exist_ok=True);expected={}
 for task,models in ev.items():
  expected[task]={}
  for name,m in models.items():
   raw=np.load(R/'evaluation'/f'{task}-{name}'/'logits.npz');arrays={'id_correct':raw['id_logits'].argmax(1)==raw['id_labels'],'id_labels':raw['id_labels']}
   for method in ['msp','energy']:
    for role in ['id','svhn','dtd','cal']:arrays[role+'_'+method]=score(raw[role+'_logits'],method)
   file=dest/f'{task}-{name}.npz';np.savez_compressed(file,**arrays)
   expected[task][name]=dict(accuracy=m['id_raw']['accuracy'],ood=m['ood'],score_file=file.name,score_sha256=sha256(file),checkpoint_sha256=m['checkpoint_sha256'])
 write_json(dest/'expected.json',dict(main_score='msp',main_fpr95='OE paper: OOD-positive, ID false alarms at nearest 95% OOD recall',models=expected))
 print('Exported small score evidence',dest)
if __name__=='__main__':main()
