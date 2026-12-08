"""Six English main slides, five-minute scripts, and two clearly marked backups."""
import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches,Pt
from PIL import Image
from docx import Document
D=Path('deliverables/oe_final');R=Path('runs/oe_scratch')
def main():
 ev=json.load(open(R/'evaluation_summary.json'));repo=json.load(open(R/'repository.json'));url=repo.get('report_url',repo['url']);timing=[35,65,65,40,30,65]
 rows=[['Task / model (MSP)','ID acc.%','SVHN AUC / FPR95','DTD AUC / FPR95']]
 for t in ['cifar10','cifar100']:
  for n in ['baseline','oe']:
   v=ev[t][n];rows.append([t.replace('cifar','C')+' '+('CE' if n=='baseline' else 'OE'),f"{v['id_raw']['accuracy']*100:.2f}",*[f"{v['ood'][o]['msp']['auroc_id_positive']:.3f} / {v['ood'][o]['msp']['fpr95_paper']:.3f}" for o in ['svhn','dtd']]])
 changes={t:100*(ev[t]['oe']['id_raw']['accuracy']-ev[t]['baseline']['id_raw']['accuracy']) for t in ev}
 resulttext=[]
 for t in ['cifar10','cifar100']:
  b,o=ev[t]['baseline'],ev[t]['oe'];resulttext.append(f"For {t.upper()}, SVHN AUROC changes from {b['ood']['svhn']['msp']['auroc_id_positive']:.3f} to {o['ood']['svhn']['msp']['auroc_id_positive']:.3f}, and DTD AUROC changes from {b['ood']['dtd']['msp']['auroc_id_positive']:.3f} to {o['ood']['dtd']['msp']['auroc_id_positive']:.3f}. The ID accuracy change is {changes[t]:+.2f} percentage points.")
 scripts=[
 ('Start with accept / reject',"What should an image classifier do when it sees something outside its known classes? A normal classifier still has to give a label. Our project adds an accept or reject decision. In this example, the model accepts a known CIFAR image and rejects a street digit from SVHN. These examples illustrate the function; the main evidence comes from the complete test sets.", '先用正常图片与未知图片说明任务。演示样例是明确选取的说明性例子，不能说所有未知图片都会拒绝。'),
 ('The full project and OE',"We use a CIFAR-adapted ResNet-18, with separate models for CIFAR-10 and CIFAR-100. Each task has forty-five thousand training images, three thousand development images, and two thousand calibration images. Our earlier energy fine-tuning was unstable. We then checked data filtering and moved to Outlier Exposure. OE keeps the usual classification loss on known images, and adds a uniform-probability target on auxiliary outliers from the author-provided cleaned 300K image pool. For the final study, we trained a stronger CE baseline to a low-learning-rate plateau and tested OE jointly from random initialization. Model selection uses development data, while the two test distributions are SVHN and DTD.", '串起完整项目：最初Energy微调→检查数据和OE小预算实验→最终收敛基线与从头联合。只讲OE一个核心目标，模型的真实最终阶段以配置和报告为准。'),
 ('A fair comparison: the same MSP score',"We use maximum softmax probability, or MSP, for both the baseline and OE. Thus, the scoring rule does not change between methods. Higher AUROC means better separation, while lower FPR95 means fewer known images raise a false alarm while approximately ninety-five percent of unknown images are detected, following the OE paper. "+' '.join(resulttext)+" The table also shows FPR95. We report the classification cost together with detection, rather than judging success from accuracy alone.", '先强调同一种MSP，再挑关键变化讲，不逐格念全表。AUROC与分类准确率是不同指标；主表FPR95按原文，是OOD召回约95%时的ID误报率；演示控制ID覆盖率，是另一操作点。'),
 ('What the score distributions show',"Blue represents ID images, orange represents SVHN, and green represents DTD. All panels use the same MSP score range and binning. We want the known images to receive higher scores and the unknown images to receive lower scores. Less overlap is visually useful, but the histogram alone is not proof of improvement. That is why we also show the full-test AUROC and FPR95 values.", '说明颜色与分数方向。图只辅助解释，所有面板统一MSP和分箱，不能用视觉效果替代测试指标。'),
 ('Known-class structure: UMAP',"This figure uses all ten thousand CIFAR-10 test images. We extract the features before the classifier and reduce them to two dimensions with UMAP. True class labels only provide the colors; they are not used to fit UMAP. The two layouts are independent. This is a qualitative view of known-class structure, not an OOD performance metric.", 'UMAP展示ID类别，所有样本都保留；类别标签只着色。不能拿簇的位置、间距或大小直接证明模型更好。'),
 ('Difficulties, solutions, and lessons',"We encountered three main difficulties. First, an inline-comment bug meant the exclusion list did not actually remove the intended classes. We fixed the parser and verified the data counts. Second, the original short baseline was not a strong reference, so we trained and checked ID convergence. Third, a large OE weight could hurt classification, so we compared weights using validation data and an explicit accuracy constraint. We learned that detection gains and classification costs must be assessed together, and that fair scores and saved evidence matter. This remains a limited benchmark study, not a guarantee for every unknown input. Our code, results, and reproduction instructions are linked here.", '三个困难各配一个解决办法，再说学到什么。历史测试已观察、数据集与网络有差别、单seed等限制见报告；不宣称普适或论文最优。')]
 prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
 def slide(title,lines=(),image=None,notes='',main_index=None):
  s=prs.slides.add_slide(prs.slide_layouts[6]);b=s.shapes.add_textbox(Inches(.5),Inches(.25),Inches(12.3),Inches(.8));b.text=title
  for p in b.text_frame.paragraphs:p.font.size=Pt(28);p.font.bold=True
  if lines:
   b=s.shapes.add_textbox(Inches(.65),Inches(1.35),Inches(12),Inches(5.35));b.text_frame.word_wrap=True
   for i,line in enumerate(lines):
    p=b.text_frame.paragraphs[0] if i==0 else b.text_frame.add_paragraph();p.text=line;p.font.size=Pt(23);p.space_after=Pt(18)
  if image:
   file=D/'figures'/image;iw,ih=Image.open(file).size;scale=min(11.9/iw,5.6/ih);ww,hh=iw*scale,ih*scale;s.shapes.add_picture(str(file),Inches((13.333-ww)/2),Inches(1.25),width=Inches(ww),height=Inches(hh))
  foot=s.shapes.add_textbox(Inches(.6),Inches(7.05),Inches(12),Inches(.25));p=foot.text_frame.paragraphs[0];run=p.add_run();run.text='Code and reproducible results: github.com/Mr-Wzy56/ml-ood-prediction';run.font.size=Pt(10);run.hyperlink.address=url
  s.notes_slide.notes_text_frame.text=notes;return s
 for i,(title,en,cn) in enumerate(scripts):
  note=f'Target: {timing[i]} seconds.\nEnglish script:\n{en}\n\n中文提示：{cn}'
  if i==0:
   s=slide('1. Can a classifier reject an unknown image?',image='accept_reject_demo.png',notes=note)
   b=s.shapes.add_textbox(Inches(.6),Inches(1.0),Inches(12),Inches(.24));b.text='Teaching a Classifier to Know What It Does Not Know | Zhiyang Wang · Yinfan Chen · Ziyang Xu'
   for p in b.text_frame.paragraphs:p.font.size=Pt(12)
  elif i==1:slide('2. The full pipeline and Outlier Exposure',[
   'CIFAR-10 / CIFAR-100 → separate ResNet-18 classifiers',
   '45k train / 3k development / 2k calibration; test: SVHN + DTD',
   'OE: classification loss + uniform-target loss; cleaned 300K outliers',
   'Converged CE baseline; matched joint-from-scratch OE',
   'Journey: early Energy → data checks and OE → final controlled study'],notes=note)
  elif i==2:
   s=slide('3. Baseline vs OE: identical MSP scoring',notes=note);table=s.shapes.add_table(len(rows),4,Inches(.5),Inches(1.5),Inches(12.3),Inches(4.6)).table
   for a,row in enumerate(rows):
    for b,text in enumerate(row):
     cell=table.cell(a,b);cell.text=text
     for p in cell.text_frame.paragraphs:p.font.size=Pt(18)
   t=s.shapes.add_textbox(Inches(.6),Inches(6.3),Inches(12),Inches(.5));t.text='AUROC ↑   FPR95 ↓ (OOD-positive, as OE paper)   |   ID accuracy cost'
   for p in t.text_frame.paragraphs:p.font.size=Pt(19)
  elif i==3:slide('4. MSP distributions: known vs unknown',image='score_distributions.png',notes=note)
  elif i==4:slide('5. ID class structure: unsupervised UMAP',image='umap_id.png',notes=note)
  else:slide('6. Difficulties, solutions, and lessons',[
   'Filtering bug → correct parsing and verified counts',
   'Short baseline → train and check ID convergence',
   'OE classification cost → validation-guided weight selection',
   'Lesson: compare the same score and report the tradeoff',
   'Limits: our backbone/data, observed benchmarks, limited seeds'],notes=note)
 # Backups are not part of the timed six-slide presentation.
 conv=R/'evidence/id_convergence.png'
 if conv.exists():
  backup=D/'figures/id_convergence_backup.png';backup.write_bytes(conv.read_bytes());slide('Backup · ID convergence checks',image=backup.name,notes='仅问答时使用，不计入5分钟主讲。收敛由低学习率阶段训练CE、开发accuracy/NLL窗口判断；不是看测试集或只看轮数。')
 backup_rows=[['Task / model (Energy)','ID acc.%','SVHN AUC / FPR95','DTD AUC / FPR95']]
 for t in ['cifar10','cifar100']:
  for n in ['baseline','oe']:
   v=ev[t][n];backup_rows.append([t.replace('cifar','C')+' '+n,f"{v['id_raw']['accuracy']*100:.2f}",*[f"{v['ood'][o]['energy']['auroc_id_positive']:.3f}/{v['ood'][o]['energy']['fpr95_paper']:.3f}" for o in ['svhn','dtd']]])
 s=slide('Backup · Energy vs Energy (never mixed with MSP)',notes='仅问答时使用。两种方法均用Energy，主表MSP不与这里交叉比较。');tb=s.shapes.add_table(len(backup_rows),4,Inches(.5),Inches(1.5),Inches(12.3),Inches(4.6)).table
 for i,row in enumerate(backup_rows):
  for j,txt in enumerate(row):
   tb.cell(i,j).text=txt
   for p in tb.cell(i,j).text_frame.paragraphs:p.font.size=Pt(18)
 prs.save(D/'Final_Presentation_OE.pptx')
 eng=[];chi=[];doc=Document()
 for i,(title,en,cn) in enumerate(scripts):
  eng.append(f'## Slide {i+1}: {title} ({timing[i]} seconds)\n\n{en}')
  chi.append(f'## 第{i+1}页（约{timing[i]}秒）\n\n{cn}')
  doc.add_heading(f'Slide {i+1} · {timing[i]} seconds',1);doc.add_paragraph(en);doc.add_paragraph('中文提示：'+cn)
 words=sum(len(en.split()) for _,en,_ in scripts);(D/'5分钟英文讲稿.md').write_text(f'# Five-minute script\n\nMain slides: 6; target time: 300 seconds; approximately {words} English words. Backup slides are for questions only.\n\n'+'\n\n'.join(eng))
 (D/'中文逐页提示.md').write_text('# 约5分钟，主讲6页，备份页不计入主讲\n\n'+'\n\n'.join(chi));doc.save(D/'5分钟逐页讲稿.docx')
 print('Presentation generated:',len(prs.slides),'total slides;',words,'spoken-script words; target 300 seconds')
if __name__=='__main__':main()
