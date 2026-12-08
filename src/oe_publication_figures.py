"""Restyle existing histograms and UMAP without changing scores or embeddings."""
import json,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D=Path('deliverables/oe_final')

def main():
    figdir=D/'figures';figdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':11,'axes.labelsize':11,'axes.titlesize':12,'axes.linewidth':.7,'xtick.labelsize':10,'ytick.labelsize':10,'legend.fontsize':10,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    colors=['#1f77b4','#ff7f0e','#2ca02c']
    fig,axes=plt.subplots(2,2,figsize=(12,5.6),sharex=True,sharey='row')
    for row,task in enumerate(['cifar10','cifar100']):
        for col,name in enumerate(['baseline','oe']):
            a=np.load(D/f'evidence/scores/{task}-{name}.npz');ax=axes[row,col]
            for key,label,color in zip(['id','svhn','dtd'],['ID','SVHN','DTD'],colors):
                ax.hist(a[key+'_msp'],bins=np.linspace(0,1,71),density=True,alpha=.60,color=color,label=label,linewidth=0)
            label='CE baseline' if name=='baseline' else 'Joint OE'
            ax.set_title(f'{chr(97+row*2+col)}  {task.upper().replace("CIFAR","CIFAR-")} | {label}',loc='left',fontweight='bold',pad=9)
            ax.set_xlim(0,1);ax.set_xticks([0,.25,.5,.75,1]);ax.set_ylabel('Density');ax.set_xlabel('MSP confidence');ax.tick_params(direction='out',length=3,width=.7)
            ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    axes[0,0].legend(frameon=False,ncol=3,loc='upper left',handlelength=1.1,columnspacing=1.)
    for ax in axes[0]:ax.tick_params(labelbottom=True)
    fig.tight_layout(pad=1.0,h_pad=1.7,w_pad=2.6)
    for ext in ['png','pdf']:fig.savefig(figdir/f'score_distributions.{ext}',dpi=220)
    plt.close(fig)
    meta=json.load(open(D/'evidence/umap_metadata.json'));classes=meta['classes'];palette=plt.get_cmap('tab10').colors;order=np.random.default_rng(42).permutation(10000)
    expected=json.load(open(D/'evidence/scores/expected.json'))
    fig,axes=plt.subplots(1,2,figsize=(12,4.9))
    for i,name in enumerate(['baseline','oe']):
        a=np.genfromtxt(D/f'evidence/umap/cifar10-{name}_coordinates.csv',delimiter=',',names=True);assert len(a)==10000
        labels=a['true_class'].astype(int);np.testing.assert_array_equal(np.bincount(labels),np.full(10,1000));ax=axes[i]
        ax.scatter(a['umap_1'][order],a['umap_2'][order],c=np.asarray(palette)[labels[order]],s=4,alpha=.65,linewidths=0,rasterized=True)
        acc=expected['models']['cifar10'][name]['accuracy'];ax.set_title(f'{chr(97+i)}  '+('CE baseline' if name=='baseline' else 'Joint OE')+f' | ID accuracy {acc:.2%}',loc='left',fontweight='bold',pad=10)
        ax.set_xlabel('UMAP 1');ax.set_ylabel('UMAP 2');ax.set_xticks([]);ax.set_yticks([]);ax.set_aspect('equal',adjustable='datalim')
        for sp in ax.spines.values():sp.set_visible(False)
    handles=[Line2D([],[],marker='o',linestyle='',color=palette[i],markersize=5,label=c) for i,c in enumerate(classes)]
    fig.legend(handles=handles,loc='lower center',ncol=5,fontsize=11,frameon=False,bbox_to_anchor=(.5,.005),columnspacing=2.3,handletextpad=.4)
    fig.tight_layout(rect=(0,.14,1,1),w_pad=2.5)
    for ext in ['png','pdf']:fig.savefig(figdir/f'umap_id.{ext}',dpi=220)
    plt.close(fig)
    demo=D/'demo';demo.mkdir(exist_ok=True)
    for p in Path('runs/oe_scratch/demo').glob('*'):
        if p.is_file():shutil.copy2(p,demo/p.name)
    (D/'design_notes.md').write_text('''# Presentation design\n\nNature-inspired research presentation: white background, black type, restrained red accents, clear panel labels and minimal table rules. This is an independent course project, not an official Nature template.\n\nScientific content is preserved: the same 70 histogram bins, [0,1] range, ID/SVHN/DTD colors, all 10,000 UMAP samples, original class colors and original coordinates. Y axes are shared within each ID-task row. No new UMAP fitting, filtering or cosmetic sample selection. Editable tables and text remain native PowerPoint objects.\n''')
    print('Publication figures generated from frozen scores and saved UMAP coordinates.')
if __name__=='__main__':main()
