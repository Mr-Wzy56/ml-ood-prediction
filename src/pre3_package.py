"""Create a small PPT package and a self-contained evidence/code/checkpoint package."""
import hashlib
import json
from pathlib import Path
import zipfile
from src.pre3_common import ROOT, sha256, write_json


def create_zip(destination, files):
    files=sorted(set(Path(p) for p in files if Path(p).is_file()))
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        manifest={}
        for p in files:
            z.write(p,str(p))
            manifest[str(p)]=sha256(p)
        z.writestr('SHA256_MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(destination) as z:
        bad=z.testzip()
        if bad:raise RuntimeError('Corrupt ZIP entry: '+bad)
    return dict(path=str(destination),bytes=Path(destination).stat().st_size,
                sha256=sha256(destination),file_count=len(files))


def main():
    acceptance=json.loads((ROOT/'acceptance.json').read_text())
    if acceptance['status']!='PASS':raise RuntimeError('Acceptance required')
    dest=Path('deliverables'); materials=list((dest/'pre3').rglob('*'))
    small=create_zip(dest/'pre3_presentation_materials.zip',materials)
    figures=create_zip(dest/'pre3_figures.zip',list((dest/'pre3'/'figures').glob('*')))
    files=list(materials)+list(Path('src').glob('*.py'))+list(Path('tests').glob('*.py'))
    files += [Path(n) for n in ['README.md','README_PRE3.md','requirements.txt','requirements-pre3.txt']]
    files += list(Path('data').glob('tinyimagenet_exclude*.txt'))
    files += [Path('runs')/n for n in ['DATA_PREPARATION.md','data_preparation.json','pre2_milestone_report.md','pre3_plan.md']]
    files += list(Path('references').glob('*'))
    for p in ROOT.rglob('*'):
        if not p.is_file() or 'audit_before_exclusion_fix' in p.parts or 'audit_before_figure_restyle' in p.parts:continue
        if p.suffix=='.pt' and p.name!='ood_final.pt':continue
        files.append(p)
    for task,ft in [('cifar10','ft2'),('cifar100','ft4')]:
        for dirname in [f'{task}-baseline',f'{task}-energy-{ft}']:
            files += list((Path('runs')/dirname).glob('*'))
        files += list((Path('runs')/f'{task}-baseline-msp').glob('*.json'))
        files.append(Path('runs')/f'{task}-baseline-msp'/'scores.npz')
    full=create_zip(dest/'pre3_reproducibility.zip',files)
    write_json(dest/'packages.json',dict(materials=small,figures=figures,reproducibility=full,
               note='No raw datasets. Presentation ZIP is enough for local PPT preparation. Reproducibility ZIP includes source, final candidate weights, original reference weights, logits and provenance.'))
    print(json.dumps(dict(materials=small,figures=figures,reproducibility=full),indent=2))

if __name__=='__main__':main()
