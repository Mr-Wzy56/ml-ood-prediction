"""Nature-inspired, editable six-slide research talk and four question backups."""
import json,math
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.oxml.ns import qn
from docx import Document
D=Path('deliverables/oe_final');R=Path('runs/oe_scratch')
BLACK='202124';GRAY='62656A';LIGHT='D6D8DB';RED='B32935';GREEN='008B60';BLUE='1F77B4';WHITE='FFFFFF';FONT='Arial'
def rgb(h):return RGBColor.from_string(h)
def main():
    ev=json.load(open(R/'evaluation_summary.json'));url=json.load(open(R/'repository.json'))['report_url'];boot=json.load(open(D/'evidence/bootstrap_results.json'));demo=json.load(open(D/'demo/metadata.json'))
    timing=[35,65,65,40,30,65]
    scripts=[
    ('The problem: accept or reject',"A classifier normally gives every image one of its known labels, even when the image is unfamiliar. Our project asks a simple question: can it also say unknown? Here, our model accepts a known CIFAR image as a cat and rejects a street digit from SVHN. The decision uses maximum softmax probability, or MSP, with a threshold fixed on ID calibration data. These are selected illustrative examples. Our conclusions come from complete test sets.", '先展示演示：已知猫接受，SVHN数字拒绝；阈值来自ID校准集。两个图片是说明性样例，不代表所有未知图片。'),
    ('The full project and OE',"We began with short Energy fine-tuning experiments, but the results were inconsistent. We checked the data, fixed an exclusion-list bug, and moved to Outlier Exposure, or OE. The idea is simple: known images keep their classification labels, while auxiliary outliers receive a uniform probability target. Both losses are active from the first training batch. We use separate ResNet-18 models for CIFAR-10 and CIFAR-100, with a cleaned 300K auxiliary image pool. CE and OE share the initialization and ID training procedure. Every final run completed one hundred twenty epochs and passed a low-learning-rate plateau check. Development data choose the model; calibration data choose the demo threshold.", '完整路线：早期Energy表现不稳定→修复数据→收敛CE基线→从头联合OE。解释正常样本CE与辅助异常均匀目标，每一轮都有OE。模型选取与演示阈值使用不同数据。'),
    ('Results: compare the same MSP score',"Every number in this main table uses the same MSP score for CE and OE. Higher AUROC and lower FPR95 indicate better OOD detection. Following the OE paper, FPR95 measures ID false alarms when approximately ninety-five percent of OOD images are detected. All four comparisons improve. On CIFAR-10 with DTD, AUROC rises from zero point nine zero three to zero point nine eight eight. On CIFAR-100 with SVHN, it rises from zero point eight two four to zero point nine four one. The ID accuracy costs are zero point three five and one point zero three percentage points. We show this tradeoff openly, rather than judging detection from classification accuracy alone.", '只挑两个关键AUROC提升讲，表中四组全部提升。ID准确率代价0.35和1.03个百分点。FPR95按OOD正类，不是演示的95%正常样本覆盖率。'),
    ('Score distributions explain the result',"The histograms give an intuitive view of the same scores. Blue is ID, orange is SVHN, and green is DTD. Both methods use the same MSP range and seventy bins; the vertical scale is shared within each row. After OE, many unknown images move toward low confidence, while many known images remain near one. Separation improves, but CIFAR-100 still has visible overlap. So the model is useful on these benchmarks, but it does not reject every unknown image.", '颜色沿用原图。分箱、分数范围固定，每行共享纵轴。C100仍有重叠，不能说完美分离；直方图帮助解释，指标才是定量依据。'),
    ('Known-class structure: UMAP',"We also inspect the known classes. This UMAP uses all ten thousand CIFAR-10 test images and features before the classifier. Labels only supply colors; they do not guide the embedding. The plots preserve the original samples and coordinates. The two layouts are independent, so cluster positions cannot be compared directly. This is qualitative evidence about ID structure, not another OOD metric.", '全部10000张CIFAR10测试图、512维特征、原有无监督UMAP坐标。类别只上色。不要通过簇位置或大小声称检测性能更好。'),
    ('Difficulties, solutions and lessons',"We learned three practical lessons. First, data checks matter: fixing the parser made the intended exclusions work. Second, a fair reference matters: we trained CE to a measured plateau instead of relying on a short run. Third, detection gains have a cost: large OE weights hurt CIFAR-100 classification, so validation guided the final weights. Our final result is better detection with a small measured accuracy loss. A paired image-bootstrap check also supports the observed AUROC gains. But we used one training seed, historical benchmarks, and a different setup from the original paper. More seeds and new domains are future work. The repository provides code, results, and a two-page report.", '逐项讲困难、解决、学到什么。补充bootstrap只说明固定模型下测试图片抽样稳定，不能替代多seed。最后点出局限和代码链接。')]
    prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    def text(s,x,y,w,h,txt,size=20,color=BLACK,bold=False,align=None):
        box=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=box.text_frame;tf.clear();tf.word_wrap=True;tf.margin_left=tf.margin_right=0;tf.margin_top=tf.margin_bottom=0
        for i,line in enumerate(str(txt).split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name=FONT;p.font.size=Pt(size);p.font.color.rgb=rgb(color);p.font.bold=bold;p.space_after=Pt(5)
            if align is not None:p.alignment=align
        return box
    def line(s,x1,y1,x2,y2,color=LIGHT,width=.8):
        sh=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2));sh.line.color.rgb=rgb(color);sh.line.width=Pt(width);sh._element.spPr.append(OxmlElement('a:effectLst'));effect=sh._element.find('.//'+qn('a:effectRef'));effect.set('idx','0') if effect is not None else None;return sh
    def frame(title,kicker,index,notes='',backup=False):
        s=prs.slides.add_slide(prs.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=rgb(WHITE)
        text(s,.65,.25,10,.23,kicker.upper(),10.5,RED,True);line(s,.65,.73,12.68,.73,BLACK,.8)
        text(s,.65,.99,12.03,.70,title,30,BLACK,True)
        foot=text(s,.65,7.03,11.1,.23,'Joint Outlier Exposure  |  Wang · Chen · Xu  |  Code and reproducible evidence',10,GRAY)
        text(s,11.85,7.01,.83,.25,('B'+str(index) if backup else f'{index:02d} / 06'),10,GRAY,align=PP_ALIGN.RIGHT)
        s.notes_slide.notes_text_frame.text=notes;return s
    def picture(s,path,x,y,w,h):
        iw,ih=Image.open(path).size;scale=min(w/iw,h/ih);ww,hh=iw*scale,ih*scale;s.shapes.add_picture(str(path),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),width=Inches(ww),height=Inches(hh))
    def table(s,rows,x,y,width,row_height,header_rows=1,widths=None,emphasize=()):
        tb=s.shapes.add_table(len(rows),len(rows[0]),Inches(x),Inches(y),Inches(width),Inches(row_height*len(rows))).table
        if widths:
            for c,w in zip(tb.columns,widths):c.width=Inches(w)
        for i,row in enumerate(rows):
            for j,v in enumerate(row):
                c=tb.cell(i,j);c.text=str(v);c.fill.solid();c.fill.fore_color.rgb=rgb(WHITE);c.margin_left=Inches(.06);c.margin_right=Inches(.06);c.margin_top=Inches(.05);c.margin_bottom=Inches(.04);c.vertical_anchor=MSO_ANCHOR.MIDDLE
                tcPr=c._tc.get_or_add_tcPr()
                for edge in ['L','R','T','B']:
                    ln=OxmlElement('a:ln'+edge);no=OxmlElement('a:noFill');ln.append(no);tcPr.append(ln)
                for p in c.text_frame.paragraphs:
                    p.font.name=FONT;p.font.size=Pt(17 if i<header_rows else 20);p.font.bold=i<header_rows or i in emphasize;p.font.color.rgb=rgb(GREEN if i in emphasize and j>=3 else BLACK);p.alignment=PP_ALIGN.LEFT if j<2 else PP_ALIGN.CENTER
        line(s,x,y,x+width,y,BLACK,1.1);line(s,x,y+row_height*header_rows,x+width,y+row_height*header_rows,BLACK,.8);line(s,x,y+row_height*len(rows),x+width,y+row_height*len(rows),BLACK,1.1)
        return tb
    notes=[f'Target: {timing[i]} seconds.\nEnglish script:\n{v[1]}\n\n中文提示：{v[2]}' for i,v in enumerate(scripts)]
    s=frame('Teaching a classifier to reject the unknown','The problem / final course project',1,notes[0])
    text(s,.65,2.0,4.15,1.3,'Recognize the known.\nReject the unfamiliar.',25,bold=True)
    text(s,.65,3.65,3.9,1.35,'A confidence score adds an accept / reject decision to an ordinary classifier.',21,GRAY)
    text(s,.65,5.35,4.1,.8,'CIFAR-10 & CIFAR-100\nResNet-18 + Outlier Exposure',16,GRAY)
    for x,key,label,color in [(5.15,'id','KNOWN / CIFAR-10',GREEN),(9.05,'ood','UNKNOWN / SVHN',RED)]:
        text(s,x,2.03,3.2,.3,label,13,color,True)
        source=D/f'demo/{key}_example.png';im=Image.open(source);scaled=D/f'demo/{key}_presentation.png';im.resize((512,512),Image.Resampling.NEAREST).save(scaled);picture(s,scaled,x,2.60,2.55,2.55)
        text(s,x,5.35,3.2,.45,'ACCEPT · cat' if key=='id' else 'REJECT · unknown',22,color,True)
        text(s,x,5.91,3.2,.4,f"MSP {demo[key+'_score']:.3f}",17,GRAY)
    text(s,5.15,6.48,7.3,.26,f"Calibration threshold = {demo['threshold']:.3f}; illustrative examples only.",12,GRAY)
    s=frame('OE learns from known labels and auxiliary outliers','Method / the full project',2,notes[1])
    for x,heading,body in [(.65,'Known images','45k ID training images\nClass labels → classification loss'),(4.85,'Shared classifier','CIFAR-adapted ResNet-18\nCE + λ × uniform-target loss'),(9.05,'Auxiliary outliers','Cleaned 300K image pool\nUniform target → less confidence')]:
        text(s,x,2.03,3.62,.38,heading,22,bold=True);line(s,x,2.57,x+3.62,2.57,RED,1.7);text(s,x,2.85,3.62,1.3,body,20)
    for x,head,body in [(.65,'Matched training','Same initialization and ID batches\nJoint OE from the first batch\n120 epochs; plateau checked'),(4.85,'Separate data roles','3k development → model choice\n2k calibration → demo threshold\nSVHN + DTD → reported tests'),(9.05,'Validation chooses λ','C10: λ = 0.5; epoch 80\nC100: λ = 0.02; epoch 120\nOne model for both OOD tests')]:
        text(s,x,4.45,3.62,.35,head,18,bold=True);text(s,x,4.99,3.62,1.25,body,17,GRAY)
    text(s,.65,6.55,12,.25,'Project journey: short Energy runs → data correction → converged CE → joint OE',13,GRAY)
    text(s,.65,6.84,12,.15,'OE: Hendrycks, Mazeika & Dietterich, ICLR 2019 (joint training: Appendix C).',9,GRAY)
    s=frame('Better OOD detection, with a measured accuracy cost','Results / identical MSP scoring',3,notes[2])
    rows=[['Task','Model','ID acc. %','SVHN\nAUROC ↑','FPR95 ↓','DTD\nAUROC ↑','FPR95 ↓']]
    for task in ['cifar10','cifar100']:
        for n in ['baseline','oe']:
            v=ev[task][n];row=[task.upper().replace('CIFAR','CIFAR-'),'CE' if n=='baseline' else 'Joint OE',f"{100*v['id_raw']['accuracy']:.2f}"]
            for ds in ['svhn','dtd']:row += [f"{v['ood'][ds]['msp']['auroc_ood_positive']:.4f}",f"{v['ood'][ds]['msp']['fpr95_paper']:.4f}"]
            rows.append(row)
    table(s,rows,.65,2.05,12.03,.64,widths=[1.65,1.63,1.6,1.85,1.65,1.95,1.7],emphasize=(2,4))
    text(s,.65,5.58,12,.47,'ID accuracy cost:  −0.35 pp on CIFAR-10   |   −1.03 pp on CIFAR-100',22,bold=True)
    text(s,.65,6.25,12,.42,'FPR95: ID false alarms at approximately 95% OOD recall (OE-paper convention).',14,GRAY)
    s=frame('OE separates known and unknown confidence','Evidence / same histograms and score',4,notes[3]);picture(s,D/'figures/score_distributions.png',.55,1.85,12.25,4.75);text(s,.65,6.60,12,.25,'Same 70 bins and score range; shared density scale within each row. CIFAR-100 still overlaps.',13,GRAY)
    s=frame('ID class structure remains organized','Evidence / qualitative UMAP',5,notes[4]);picture(s,D/'figures/umap_id.png',.55,1.85,12.25,4.75);text(s,.65,6.60,12,.25,'All 10,000 ID images · labels only color points · independent layouts · not an OOD metric',13,GRAY)
    s=frame('What changed, and what we learned','Reflection / difficulties and solutions',6,notes[5])
    for y,head,fix,lesson in [(2.03,'Filtering bug','Correct the exclusion parser','Check the data before training'),(3.20,'Short baseline','Train CE to a measured plateau','Use a fair reference'),(4.37,'ID–OOD tradeoff','Choose the OE weight on validation','Report detection and accuracy')]:
        text(s,.65,y,3.1,.42,head,21,bold=True);text(s,4.18,y,4.1,.55,fix,20);text(s,8.72,y,3.96,.65,lesson,19,GREEN);line(s,.65,y+.85,12.68,y+.85,LIGHT,.6)
    text(s,.65,5.74,12,.65,'Scope: one seed, observed benchmarks, different backbone/data from the paper.',17,GRAY)
    link=text(s,.65,6.40,12,.35,url,14,RED,bold=True)
    s=frame('How the ID plateau was checked','Backup / convergence evidence',1,'问答备用；不计入主讲。100轮退火后至少20轮最低学习率，训练CE和开发集指标窗口平台判据；不是看测试集。',True);picture(s,R/'evidence/id_convergence.png',.65,1.85,12.03,4.9)
    s=frame('Why CIFAR-100 uses a smaller OE weight','Backup / validation-only decisions',2,'问答备用。0.5和0.1均不满足C100开发准确率代价约束，0.02满足。表为每个run最高ID开发准确率；最终epoch按辅助验证AUROC选，所以不一定是最高ID epoch。',True)
    vr=[['Task','λ / model','Best dev %','Within 1 pp?']]
    for task in ['cifar10','cifar100']:
        ce=json.load(open(R/f'{task}-ce/completed.json'));vr.append([task.upper(),'CE',f"{ce['best_dev_accuracy']*100:.2f}",'Reference'])
        for p in sorted(R.glob(task+'-oe_w*/completed.json')):
            c=json.load(open(p));vr.append([task.upper(),str(c['config']['weight']),f"{100*c['best_dev_accuracy']:.2f}",'Yes' if c['best_dev_accuracy']>=ce['best_dev_accuracy']-.01 else 'No'])
    table(s,vr,.65,1.95,12.03,.52,widths=[3,2.5,3,3.53]);text(s,.65,6.36,12,.4,'Highest eligible auxiliary-validation MSP AUROC selects the checkpoint, not the OOD test score.',13,GRAY)
    s=frame('AUROC gains under paired image resampling','Backup / frozen models, 1,000 bootstrap draws',3,'只反映固定模型、固定数据集内的图片抽样不确定性。不能替代多训练seed，也不能证明新分布普适性；不用于重新选模型。',True)
    br=[['ID task','OOD','Δ AUROC','95% interval']]
    for v in boot['auroc']:br.append([v['task'].upper(),v['ood'].upper(),f"{v['change']:+.4f}",f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"])
    table(s,br,.65,2.1,12.03,.64,widths=[3,2.2,2.8,4.03]);text(s,.65,5.79,12,.7,'Conditional on one trained seed. These intervals measure image sampling, not training variability.',18,GRAY)
    s=frame('Energy compared with Energy','Backup / secondary score, never mixed with MSP',4,'只在被问到Energy时使用。两边都用Energy，主结论依旧统一MSP，不做跨评分规则比较。',True)
    er=[['Task','Model','SVHN AUC / FPR95','DTD AUC / FPR95']]
    for task in ['cifar10','cifar100']:
        for n in ['baseline','oe']:
            v=ev[task][n];er.append([task.upper(),'CE' if n=='baseline' else 'Joint OE',*[f"{v['ood'][ds]['energy']['auroc_ood_positive']:.4f} / {v['ood'][ds]['energy']['fpr95_paper']:.4f}" for ds in ['svhn','dtd']]])
    table(s,er,.65,2.1,12.03,.64,widths=[2.2,2,3.9,3.93],emphasize=(2,4));text(s,.65,5.79,12,.7,'Main conclusion uses MSP for both models. This table is a separate, paired Energy check.',18,GRAY)
    prs.save(D/'Final_Presentation_OE.pptx')
    eng=[];chi=[];doc=Document()
    for i,(title,en,cn) in enumerate(scripts):
        eng.append(f'## Slide {i+1}: {title} ({timing[i]} seconds)\n\n{en}');chi.append(f'## 第{i+1}页（约{timing[i]}秒）\n\n{cn}');doc.add_heading(f'Slide {i+1} · {timing[i]} seconds',1);doc.add_paragraph(en);doc.add_paragraph('中文提示：'+cn)
    words=sum(len(en.split()) for _,en,_ in scripts);(D/'5分钟英文讲稿.md').write_text(f'# Five-minute script\n\nSix main slides, 300 seconds, approximately {words} words. Four backup slides are excluded from the timed talk. Rehearse at a comfortable pace; actual timing must remain 4–6 minutes.\n\n'+'\n\n'.join(eng));(D/'中文逐页提示.md').write_text('# 主讲6页，备份4页不计入五分钟\n\n'+'\n\n'.join(chi));doc.save(D/'5分钟逐页讲稿.docx')
    (D/'evidence/presentation_spec.json').write_text(json.dumps(dict(main_slides=6,backup_slides=4,planned_seconds=timing,total_seconds=sum(timing),script_words=words,style='Nature-inspired; independent course template, no Nature logo',editable_tables=True),indent=2))
    print('Nature-inspired presentation:',len(prs.slides),'slides;',words,'spoken words; 300 seconds')
if __name__=='__main__':main()
