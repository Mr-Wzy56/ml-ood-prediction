"""MSP-only accept/reject demo for the locked OE checkpoint."""
import json,argparse
from pathlib import Path
from PIL import Image
import torch
from src.pre3_common import load_model
from src.data import transforms_for

def main():
 p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('--task',choices=['cifar10','cifar100'],default='cifar10');p.add_argument('--model',choices=['baseline','oe'],default='oe');a=p.parse_args()
 r=Path('runs/oe_scratch');metric=json.load(open(r/'evaluation'/f'{a.task}-{a.model}'/'metrics.json'))
 threshold=metric['thresholds']['msp'];device='cuda' if torch.cuda.is_available() else 'cpu';m,_=load_model(metric['checkpoint'],device);m.eval()
 x=transforms_for(False)(Image.open(a.image).convert('RGB').resize((32,32),Image.Resampling.BILINEAR))
 with torch.no_grad():z=m(x[None].to(device));s=float(z.double().softmax(1).max());pred=int(z.argmax(1))
 card=Path('deliverables/oe_final/selected_models.json')
 names=json.load(open(card))['class_names'][a.task] if card.exists() else None
 print(json.dumps(dict(task=a.task,model=a.model,score_type='MSP',score=s,threshold=threshold,accepted=s>=threshold,class_index=pred if s>=threshold else None,class_name=names[pred] if names and s>=threshold else None),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
