"""OE-only final material, identical MSP metric rule for all main comparisons."""
import csv,json,shutil
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision import datasets
from src.data import SVHNParquet
from src.pre3_common import score,write_json,sha256
from src.metrics import detection_metrics
from docx import Document
from docx.shared import Pt,Inches
from reportlab.platypus import SimpleDocTemplate,Paragraph,Table,TableStyle,Spacer,PageBreak
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
R=Path('runs/oe_scratch');D=Path('deliverables/oe_final')
def read(p):return json.loads(Path(p).read_text())
def main():
 D.mkdir(parents=True,exist_ok=True);figdir=D/'figures';figdir.mkdir(exist_ok=True);ev=read(R/'evaluation_summary.json');lock=read(R/'selection_lock.json');repo=read(R/'repository.json');repo_url=repo.get('report_url',repo['url']);checks=[];rows=[]
 mainrows=[['ID / model (all MSP)','Accuracy %','SVHN AUC / FPR95','DTD AUC / FPR95']]
 for task in ['cifar10','cifar100']:
  for name in ['baseline','oe']:
   v=ev[task][name];a=np.load(R/'evaluation'/f'{task}-{name}'/'logits.npz')
   assert sha256(v['checkpoint'])==v['checkpoint_sha256'];checks.append(task+'/'+name+' checkpoint')
   assert float((a['id_logits'].argmax(1)==a['id_labels']).mean())==v['id_raw']['accuracy']
   for method in ['msp','energy']:
    for o in ['svhn','dtd']:
     m=detection_metrics(score(a['id_logits'],method),score(a[o+'_logits'],method))
     for k,val in m.items():assert abs(val-v['ood'][o][method][k])<1e-12;checks.append(task+'/'+name+'/'+o+'/'+method+'/'+k)
     from src.oe_metrics import paper_metrics
     pm=paper_metrics(score(a['id_logits'],method),score(a[o+'_logits'],method))
     for key,value in pm.items():assert abs(value-v['ood'][o][method][key])<1e-12;checks.append(task+'/'+name+'/'+o+'/'+method+'/'+key)
     legacy=dict(m);legacy['fpr95_at_id_recall95_legacy']=legacy.pop('fpr95_ood')
     rows.append(dict(task=task,model=name,score=method,accuracy=v['id_raw']['accuracy'],dataset=o,**legacy,**pm))
   mainrows.append([task.replace('cifar','C')+' '+name,f"{100*v['id_raw']['accuracy']:.2f}",*[f"{v['ood'][o]['msp']['auroc_id_positive']:.4f} / {v['ood'][o]['msp']['fpr95_paper']:.4f}" for o in ['svhn','dtd']]])
  selected=read(Path(lock['selected'][task]['checkpoint']).parent/'selected.json');assert selected['eligible'];checks.append(task+' dev accuracy gate passed')
 def mdtab(table):return '\n'.join('| '+' | '.join(row)+' |' for row in [table[0],['---']*len(table[0]),*table[1:]])
 with (D/'all_results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (D/'主结果表.md').write_text('所有主表模型均用 MSP，越大越倾向ID。AUROC↑、FPR95↓；FPR95采用原文OOD为正类口径（约95%异常召回时的ID误报率）。\n\n'+mdtab(mainrows))
 # Established histogram style; identical score and bins in every panel.
 plt.rcdefaults();fig,axes=plt.subplots(2,2,figsize=(12,5.5))
 for i,t in enumerate(['cifar10','cifar100']):
  for j,n in enumerate(['baseline','oe']):
   a=np.load(R/'evaluation'/f'{t}-{n}'/'logits.npz');ax=axes[i,j]
   for role,label in [('id','ID test'),('svhn','SVHN'),('dtd','DTD')]:ax.hist(score(a[role+'_logits'],'msp'),bins=np.linspace(0,1,71),alpha=.6,density=True,label=label)
   ax.set_title(t.upper()+' '+('Converged CE' if n=='baseline' else 'OE')+' + MSP');ax.set_xlabel('MSP (higher = more ID-like)');ax.set_ylabel('density')
   if i==j==0:ax.legend(fontsize=8)
 fig.suptitle('MSP score distributions: same score for baseline and OE',fontsize=13);fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(figdir/f'score_distributions.{ext}',dpi=140)
 plt.close(fig)
 # Illustrative demo: deterministic first successful examples; selection is disclosed.
 a=np.load(R/'evaluation/cifar10-oe/logits.npz');metric=ev['cifar10']['oe'];th=metric['thresholds']['msp']
 ids=score(a['id_logits'],'msp');ood=score(a['svhn_logits'],'msp');correct=a['id_logits'].argmax(1)==a['id_labels']
 idi=int(np.flatnonzero((ids>=th)&correct)[0]);oi=int(np.flatnonzero(ood<th)[0]);cid=datasets.CIFAR10('data',train=False);svhn=SVHNParquet(transform=None)
 idimg=cid[idi][0];oimg=svhn[oi][0];demo=R/'demo';demo.mkdir(exist_ok=True);idimg.save(demo/'id_example.png');oimg.save(demo/'ood_example.png')
 fig,axs=plt.subplots(1,2,figsize=(8,4))
 for ax,img,title,s,decision in [(axs[0],idimg,'CIFAR-10 ID: '+cid.classes[int(a['id_logits'][idi].argmax())],ids[idi],'ACCEPT'),(axs[1],oimg,'SVHN unknown',ood[oi],'REJECT')]:
  ax.imshow(img);ax.axis('off');ax.set_title(title+f'\nMSP={s:.3f}, threshold={th:.3f}\n'+decision,color='tab:green' if decision=='ACCEPT' else 'tab:red')
 fig.text(.5,.02,'Illustrative first accepted-correct ID and first rejected OOD; not aggregate performance.',ha='center',fontsize=8);fig.tight_layout(rect=(0,.05,1,1))
 for ext in ['png','pdf']:fig.savefig(figdir/f'accept_reject_demo.{ext}',dpi=140)
 plt.close(fig);write_json(R/'demo/metadata.json',dict(id_index=idi,ood_index=oi,threshold=th,id_score=float(ids[idi]),ood_score=float(ood[oi]),selection='First accepted-correct ID and first rejected SVHN, illustrative only'))
 # Plain-language course presentation, no unrelated method families in the main story.
 changes=[]
 for t in ['cifar10','cifar100']:
  b,o=ev[t]['baseline'],ev[t]['oe'];drop=100*(b['id_raw']['accuracy']-o['id_raw']['accuracy']);changes.append(f"{t.upper()}：ID accuracy {100*b['id_raw']['accuracy']:.2f}% → {100*o['id_raw']['accuracy']:.2f}%，变化 {-drop:+.2f} 个百分点。")
 configs={t:read(Path(lock['selected'][t]['checkpoint']).parent/'config.json') for t in lock['selected']}
 text='''# OE 最终汇报说明

主线：给分类器看辅助异常图片，使它对未知输入不再过分自信。主表统一 MSP；Energy 只在完整 CSV 中做同分数对照。

## 直接使用的主结果

'''+mdtab(mainrows)+'\n\n'+'\n'.join(changes)+'''

## 汇报顺序

1. 先展示接受/拒绝演示：左边已知图片被接受，右边未知图片被拒绝。示例有明确选取规则，不代替全测试集指标。
2. 用一句话讲 OE：正常图片照常学习类别，辅助异常图片则让各类别概率尽量均匀。
3. 展示统一 MSP 的 AUROC/FPR95 表，并承认实际准确率变化。
4. 展示 `figures/score_distributions.png`：同一颜色代表同一数据集，baseline 和 OE 均为 MSP，图例、范围和分箱相同。
5. 展示 `figures/umap_id.png`：同样的 10,000 张 ID 图片，无监督降维，标签只用来着色。
6. 结尾说明：结果局限在所测基准；历史测试集已被观察，不宣称全新盲测或通用未知检测。

## 方法与原论文的关系

按 OE 官方实现检查了均匀目标损失、ID/异常联合前向、1:2 batch比例、异常 crop/flip 增强、Nesterov 和逐步余弦学习率。也比较了冻结BN与不同OE权重，并考察作者提供的300K辅助图片。原文附录C也研究从头联合OE；本项目使用不同网络和辅助数据，所以不能写成完整复现原论文最优数值。所有尝试均在实验记录中保留。

模型和epoch按辅助验证AUROC选择，开发集准确率最多下降1个百分点；这个约束不保证测试集也恰好下降不超过1个百分点，测试值以表格为准。两个任务共用主评分MSP，不为每个测试集另挑评分或模型。校准集设接受阈值，AUROC/主表FPR95按原文OOD正类口径在测试ROC上计算，演示则控制ID覆盖率，两者不要混为一谈。

## 解释边界

UMAP只是ID类别分布的定性观察，不能替代分类准确率或OOD指标。联合BN、辅助数据和训练预算可能同时变化，不能把全部提升都归因于单个因素。当前CE基线与联合OE从相同随机初始化训练，先做100轮余弦退火，再至少20轮低学习率平台检查；实际轮数以日志为准。不是SOTA比较。新修订是固定划分和初始权重上的探索，只有实际运行的seed才能写入报告。
'''
 (D/'汇报说明与讲稿.md').write_text(text)
 labels={t:(datasets.CIFAR10 if t=='cifar10' else datasets.CIFAR100)('data',train=True).classes for t in ['cifar10','cifar100']}
 write_json(D/'selected_models.json',dict(selected=lock['selected'],configs=configs,class_names=labels))
 qa=[('从头联合版与原论文有何关系？','原文附录C本来就验证了从头联合OE，官方公开主脚本则采用预训练后微调。本项目对应附录C的训练方式，但网络和辅助数据不同，不宣称原论文数值完全复现。'),('怎么判断ID收敛？','先逐步降低学习率，再至少20轮低学习率检查训练损失和开发集指标。若仍明显改善就延长；不看测试集做收敛判定，也不把训练轮数达到某个数字当作充分证据。'),('OE 是什么？','正常图片使用分类交叉熵，辅助异常使用均匀目标交叉熵，让模型遇到异常时降低对单一类别的自信。'),('为什么坚持统一MSP？','这样比较的是训练方式带来的差异。Energy可以另做一张Baseline+Energy与OE+Energy的对照，但不能与MSP混在同一结论中。'),('为什么不用原论文所有设置？','我们保留已有ResNet-18、课程预算和数据划分，参照官方OE训练细节适配；辅助数据来源、模型结构等差别会公开说明。'),('准确率下降算不算失败？','OOD检测是主目标，但分类代价必须公开。我们在开发集限制下降幅度，测试集只报告实际结果，不把较大的下降描述成很小。'),('怎么防止挑测试集最好结果？','模型与epoch按开发准确率门槛和辅助验证MSP AUROC选择，写入选择锁；同一任务的SVHN和DTD共用模型与MSP。历史测试已经观察过，因此只宣称探索性结果。'),('演示是不是挑过样本？','是说明性示例，固定取第一个正确接受的ID和第一个拒绝的SVHN。索引和分数保存在demo元数据；总体结论只看全量测试指标。'),('FPR95与演示阈值有何关系？','主表FPR95按原文以OOD为正类：找出约95%异常时正常图片的误报率。演示阈值则来自ID校准集、目标保留95%正常图片；这是不同操作点，不能混为一谈。旧ID召回95%口径已另行保存。'),('UMAP说明了什么？','它将分类前512维特征无监督降到二维，真实类别只着色；两边布局独立，不能根据簇的位置或大小判断谁更好。'),('300K有数据泄漏吗？','使用作者提供的清理数据，并移除了与CIFAR训练/测试及辅助验证完全重复的37张图片；这不保证所有语义完全不重叠。若最终模型未使用300K，会在配置中说明。')]
 (D/'答辩问答.md').write_text('\n\n'.join('## '+q+'\n'+a for q,a in qa))
 doc=Document();doc.styles['Normal'].font.size=Pt(10)
 for line in text.splitlines():
  if line.startswith('# '):doc.add_heading(line[2:],0)
  elif line.startswith('## '):doc.add_heading(line[3:],1)
  elif line:doc.add_paragraph(line)
 for q,a in qa:doc.add_heading(q,2);doc.add_paragraph(a)
 doc.save(D/'中文讲稿与答辩.docx')
 # Concise English submission, exactly two pages.
 sty=getSampleStyleSheet();sty.add(ParagraphStyle(name='BodyOE',fontSize=10,leading=13,spaceAfter=7));story=[];doc=Document()
 sec=doc.sections[0];sec.page_width=Inches(8.2677);sec.page_height=Inches(11.6929);sec.left_margin=sec.right_margin=Inches(.625);sec.top_margin=Inches(.45);sec.bottom_margin=Inches(.42)
 normal=doc.styles['Normal'];normal.font.name='Calibri';normal.font.size=Pt(10);normal.paragraph_format.line_spacing=Pt(12.5);normal.paragraph_format.space_after=Pt(5)
 for name in ['Heading 2','Title']:
  st=doc.styles[name];st.font.size=Pt(11 if name=='Heading 2' else 15);st.paragraph_format.space_before=Pt(6);st.paragraph_format.space_after=Pt(4)

 def para(h,t):story.extend([Paragraph(h,sty['Heading2']),Paragraph(escape(t),sty['BodyOE'])]);doc.add_heading(h,2);doc.add_paragraph(t)
 title='Teaching a Classifier to Reject Unknown Images with Outlier Exposure';story.append(Paragraph(title,sty['Title']));doc.add_heading(title,0)
 authors='Zhiyang Wang, Yinfan Chen, Ziyang Xu | Final course project';story.append(Paragraph(authors,sty['BodyOE']));doc.add_paragraph(authors)
 para('1. Goal and method','A standard classifier must assign every image to a known class, even when the image is unfamiliar. We investigate Outlier Exposure (OE): train known images with ordinary class labels, and train auxiliary outliers toward a uniform class probability distribution. Our focus is OOD rejection, measured by AUROC (higher is better) and FPR95 (lower is better). ID accuracy is reported as a cost. This project adapts an existing method rather than introducing a new algorithm.')
 para('2. Data and implementation','We use separately trained CIFAR-10 and CIFAR-100 ResNet-18 classifiers. The fixed split is 45,000 training, 3,000 development and 2,000 calibration images. SVHN (26,032) and DTD (1,880) are OOD benchmarks. We checked OE against the official code: uniform-target loss, joint forward pass, ID/auxiliary batch sizes 128/256, crop/flip augmentation, Nesterov SGD and per-step cosine learning rates. Initial short-run exploration motivated the stronger ID baseline. The final joint-training experiment uses the author-provided 300K auxiliary pool and the OE uniform-target objective from the first batch; the official main script uses ID pretraining followed by OE fine-tuning, while Appendix C also evaluates joint training from scratch. We follow that joint setting with a different backbone and auxiliary pool. Exact ID/auxiliary-validation duplicates were removed from the latter.')
 para('3. Fair comparison','Every model in the main table uses the same raw MSP scoring rule. We also save paired Energy results separately. CE and joint OE start from the same random parameter initialization and use the same ID batches and augmentations. Both use a 100-epoch cosine schedule followed by at least 20 epochs of minimum-learning-rate verification. ID training-loss and development curves determine operational convergence, without using test metrics. OE configuration and epoch selection maximize auxiliary-validation MSP AUROC among checkpoints whose development accuracy falls no more than one percentage point below the converged CE baseline. A disjoint, class-held-out Tiny ImageNet subset supplies auxiliary validation (17,500 images for C10 and 16,000 for C100). The calibration set determines the demo rejection threshold; test ROC curves determine AUROC/FPR95. Following OE Section 4.1, OOD is positive for main FPR95: ID false alarms at nearest 95% OOD recall. The historical ID-recall95 convention is retained separately; AUROC is unchanged by reversing labels and score direction together.')
 tab=Table(mainrows,colWidths=[160,65,140,140]);tab.setStyle(TableStyle([('FONTSIZE',(0,0),(-1,-1),8),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8eff6')),('GRID',(0,0),(-1,-1),.3,colors.lightgrey),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]));story.append(tab)
 tb=doc.add_table(rows=0,cols=4);tb.style='Light Shading Accent 1'
 for row in mainrows:
  for c,v in zip(tb.add_row().cells,row):c.text=v
 story.append(PageBreak());doc.add_page_break()
 para('4. Results and classification cost','The table compares the newly converged CE baseline with joint-from-scratch OE using the same MSP rule. Improvements must be read together with their classification cost. AUROC improves and FPR95 decreases on all four task/OOD pairs. For example, C10/DTD AUROC rises from 0.9029 to 0.9881, and C100/SVHN from 0.8238 to 0.9413. The exact ID accuracy changes (percentage points) from CE to OE are: '+ '; '.join(f"{t.upper()} {100*(ev[t]['oe']['id_raw']['accuracy']-ev[t]['baseline']['id_raw']['accuracy']):+.2f}" for t in ['cifar10','cifar100'])+'. A development accuracy constraint is not a guarantee of the same test accuracy change. We report measured values rather than assuming the cost is small.')
 for t,cfg in configs.items():para(t.upper()+' selected setup',f"OE weight {cfg['weight']}, BN policy {cfg.get('bn','joint')}, auxiliary source {cfg.get('aux',cfg.get('aux_source','filtered Tiny ImageNet'))}, initial lr {cfg['lr']}, selected epoch "+str(read(Path(lock['selected'][t]['checkpoint']).parent/'selected.json')['epoch'])+' (joint-from-scratch training; exact completed epoch count and convergence checks are supplied). The initialization and selection records are hashed and packaged.')
 para('5. Demonstration and visual evidence','The opening demo accepts an illustrative known CIFAR image and rejects an illustrative SVHN image. Example indices, scores and threshold are recorded; examples do not replace full-dataset metrics. MSP distribution histograms use the same score, binning and colors for baseline and OE. UMAP visualizes all 10,000 CIFAR-10 ID test images using 512-dimensional pre-classifier features. Class labels color the plot but are not used to fit UMAP. Independent two-dimensional layouts are qualitative and cannot prove OOD performance.')
 para('6. Difficulties, lessons and scope','We fixed a parsing bug that had prevented auxiliary class exclusions from working. We also found that a high auxiliary-validation AUROC alone can hide an unacceptable ID accuracy loss; this motivated the explicit accuracy constraint. The new CE baseline is trained to a declared low-learning-rate plateau before it is used as the final reference. The final comparison uses one seed (42), so statistical significance is not established. This operational plateau is not proof of a global optimum, and our ResNet/data setting is not a full numerical replication of the original OE paper. SVHN/DTD and the original ID holdout were observed in previous stages; revised results remain exploratory. Auxiliary image deduplication does not prove semantic disjointness. We preserve all attempted configurations, failures, raw logits and code for reproducibility, and do not claim universal unknown detection.')
 para('References and reproducibility','Hendrycks and Gimpel (2017), maximum softmax probability; Hendrycks, Mazeika and Dietterich (ICLR 2019), Deep Anomaly Detection with Outlier Exposure. Official code: github.com/hendrycks/outlier-exposure. Source, dependencies, model weights, selection locks and raw results are provided in the reproduction archive; raw datasets are downloaded separately. Repository: '+repo_url+'.')
 SimpleDocTemplate(str(D/'Final_Report_OE.pdf'),pagesize=A4,leftMargin=45,rightMargin=45,topMargin=32,bottomMargin=30).build(story);doc.save(D/'Final_Report_OE.docx')
 import pymupdf
 assert len(pymupdf.open(D/'Final_Report_OE.pdf'))==2
 write_json(R/'acceptance.json',dict(status='PASS',checks=len(checks),details=checks,report_pages=2,main_score='msp',main_fpr95='OOD-positive, as OE paper Section4.1'))
 shutil.copy2(R/'acceptance.json',D/'acceptance.json')
 # Simple editable six-slide story, with explicit speaker notes.
 from pptx import Presentation
 from pptx.util import Pt as PPTPt
 prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
 def slide(title,lines=(),image=None,notes=''):
  s=prs.slides.add_slide(prs.slide_layouts[6]);b=s.shapes.add_textbox(Inches(.5),Inches(.3),Inches(12.3),Inches(.7));b.text=title
  for p in b.text_frame.paragraphs:p.font.size=PPTPt(28);p.font.bold=True
  b=s.shapes.add_textbox(Inches(.6),Inches(1.2),Inches(12),Inches(5.7));b.text_frame.word_wrap=True
  for i,line in enumerate(lines):p=b.text_frame.paragraphs[0] if i==0 else b.text_frame.add_paragraph();p.text=line;p.font.size=PPTPt(23);p.space_after=PPTPt(20)
  if image:
   from PIL import Image
   iw,ih=Image.open(figdir/image).size;scale=min(11.9/iw,5.7/ih);ww,hh=iw*scale,ih*scale
   s.shapes.add_picture(str(figdir/image),Inches((13.333-ww)/2),Inches(1.3),width=Inches(ww),height=Inches(hh))
  s.notes_slide.notes_text_frame.text=notes;return s
 slide('1. 从接受 / 拒绝演示开始',image='accept_reject_demo.png',notes='演示是说明性选择，索引保留。先介绍正常图像应该识别，未知图像应该拒绝；拒绝阈值来自ID校准集。')
 slide('2. OE：对未知图片少一点自信',['正常图片：交叉熵学习正确类别','辅助异常图片：让各类别概率尽量均匀','主指标：AUROC ↑ / FPR95 ↓','全程统一 MSP；准确率变化如实报告'],notes='已有方法复现与适配，非算法创新。主表不能将MSP与Energy交叉比较。')
 s=slide('3. Baseline 与 OE：同一种 MSP 分数',notes='读SVHN、DTD的AUC和FPR95，再说明ID准确率变化。CE提供相同初始化与训练日程的对照。')
 tb=s.shapes.add_table(len(mainrows),4,Inches(.5),Inches(1.4),Inches(12.3),Inches(4.9)).table
 for i,row in enumerate(mainrows):
  for j,v in enumerate(row):tb.cell(i,j).text=v
  for c in tb.rows[i].cells:
   for p in c.text_frame.paragraphs:p.font.size=PPTPt(16)
 slide('4. MSP 分数分布：已知与未知能否分开',image='score_distributions.png',notes='同样70个分箱，范围0到1，颜色一致。高分代表更像ID。图与主表都使用MSP。')
 slide('5. ID 内部类别的 UMAP 可视化',image='umap_id.png',notes='相同10000张图片，全样本包含误分类，类别只着色。不同布局位置不可直接比较；UMAP不等同OOD检测证据。')
 slide('6. 结论与限制',changes+['主结论以统一 MSP 的全量测试指标为准','历史基准上的探索结果；不宣称通用未知检测','成员分工 / 课程仓库地址：按实际情况填写'],notes='引用OE原论文和官方代码。准确率是否下降很小取决于实测值；不要掩盖失败配置。')
 prs.save(D/'Final_Presentation_OE.pptx');print('OE materials generated; 2-page report, 6 slides; checks',len(checks))
if __name__=='__main__':main()
