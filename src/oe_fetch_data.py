"""Prepare the exact data formats used by the final experiment.

Parquet sources are pinned to immutable HuggingFace revisions and SHA256.
Existing mismatched files are rejected; verified files are never redownloaded.
"""
import argparse,hashlib,json,urllib.request
from pathlib import Path
from src.prepare_data import verify_cifar,reconstruct_tinyimagenet,verify_ood_parquets

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');p.add_argument('--endpoint',default='https://huggingface.co');a=p.parse_args()
    manifest=json.load(open('references/oe_original/data_sources.json'))
    names=Path(manifest['tiny_class_mapping']);assert digest(names)==manifest['tiny_class_mapping_sha256'],'Class mapping changed'
    if not a.verify_only:
        from torchvision import datasets
        for cls in [datasets.CIFAR10,datasets.CIFAR100]:
            for train in [True,False]:cls('data',train=train,download=True)
    verified=[]
    for item in manifest['files']:
        path=Path(item['path'])
        if not path.exists():
            if a.verify_only:raise FileNotFoundError(path)
            path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.part')
            url=item['url'].replace('https://huggingface.co',a.endpoint.rstrip('/'))
            print('Downloading',path,flush=True)
            with urllib.request.urlopen(url,timeout=60) as response,tmp.open('wb') as f:
                while True:
                    block=response.read(4*1024*1024)
                    if not block:break
                    f.write(block)
            if tmp.stat().st_size!=item['bytes'] or digest(tmp)!=item['sha256']:raise RuntimeError('Downloaded data differ from the experiment: '+str(tmp))
            tmp.replace(path)
        if path.stat().st_size!=item['bytes'] or digest(path)!=item['sha256']:raise RuntimeError('Existing file differs from the experiment; preserve it separately before retrying: '+str(path))
        print('SHA256 verified:',path,flush=True);verified.append(str(path))
    stats=dict(cifar=verify_cifar(Path('data')))
    reconstruct_tinyimagenet(Path('data/_parquet/tiny_train.parquet'),Path('data'));stats['ood']=verify_ood_parquets(Path('data'))
    output=Path('runs/oe_scratch/data_integrity.json');output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(status='PASS',verified_files=verified,pinned_hf_revisions=True,statistics=stats),indent=2));print('Exact final-data integrity: PASS')
if __name__=='__main__':main()
