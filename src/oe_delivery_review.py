"""Check final artifacts and write a plain-language submission checklist."""
import json,re,unicodedata,hashlib
import numpy as np
from pathlib import Path
import pymupdf
from pptx import Presentation
from docx import Document
D=Path('deliverables/oe_final');R=Path('runs/oe_scratch')
def norm(s):return ''.join(unicodedata.normalize('NFKC',s).split())
def main():
    report=pymupdf.open(D/'Final_Report_OE.pdf');render=pymupdf.open(D/'Final_Presentation_OE.pdf');deck=Presentation(D/'Final_Presentation_OE.pptx');spec=json.load(open(D/'evidence/presentation_spec.json'))
    assert len(report)==2 and len(deck.slides)==len(render)==9
    assert 240<=spec['total_seconds']<=360 and spec['main_slides']==6 and spec['backup_slides']==3
    native_tables=0
    for i,(s,p) in enumerate(zip(deck.slides,render)):
        visible=norm(p.get_text())
        for sh in s.shapes:
            assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=deck.slide_width+10 and sh.top+sh.height<=deck.slide_height+10,(i,sh.name)
            texts=[sh.text] if sh.has_text_frame else []
            if sh.has_table:native_tables+=1;texts += [c.text for row in sh.table.rows for c in row.cells]
            for txt in texts:assert not norm(txt) or norm(txt) in visible,('Missing rendered text',i+1,txt)
    assert native_tables==0,'All displayed tables must be genuine LaTeX crops'
    rendering=json.load(open(D/'evidence/table_rendering.json'))
    for index,name in [(2,'main_results'),(7,'weight_validation'),(8,'bootstrap')]:
        info=rendering[name];digest=hashlib.sha256(Path(info['png']).read_bytes()).hexdigest();assert digest==info['png_sha256']
        pictures=[sh.image.blob for sh in deck.slides[index].shapes if sh.shape_type==13]
        assert any(hashlib.sha256(blob).hexdigest()==digest for blob in pictures),(index,name)
        assert hashlib.sha256(Path(info['source']).read_bytes()).hexdigest()==info['source_sha256']
    distribution=json.load(open(D/'evidence/distribution_spec.json'))
    for task in ['cifar10','cifar100']:
        for name in ['baseline','oe']:
            scores=np.load(D/f'evidence/scores/{task}-{name}.npz')
            for score in distribution['scores']:
                edges=distribution['msp_edges'] if score=='msp' else distribution['energy_edges'][task]
                assert len(edges)==71
                for role in ['id','svhn','dtd']:assert np.histogram(scores[role+'_'+score],bins=edges)[0].sum()==len(scores[role+'_'+score])
    ev=json.load(open(R/'evaluation_summary.json'));lock=json.load(open(R/'selection_lock.json'));table=(D/'latex/tables/main_results.tex').read_text();gains={}
    for task in ['cifar10','cifar100']:
        for name in ['baseline','oe']:
            v=ev[task][name];assert f"{100*v['id_raw']['accuracy']:.2f}" in table
            for ds in ['svhn','dtd']:
                for score in ['msp','energy']:
                    for key in ['auroc_ood_positive','fpr95_paper']:assert f"{v['ood'][ds][score][key]:.4f}" in table
        for ds in ['svhn','dtd']:
            for score in ['msp','energy']:
                b,o=ev[task]['baseline']['ood'][ds][score],ev[task]['oe']['ood'][ds][score];assert o['auroc_ood_positive']>b['auroc_ood_positive'] and o['fpr95_paper']<b['fpr95_paper']
        for key in ['baseline','checkpoint']:
            run=Path(lock['selected'][task][key]).parent;done=json.load(open(run/'completed.json'));assert done['convergence']['converged'] and done['epochs']==120
    boot=json.load(open(D/'evidence/bootstrap_results.json'));assert boot['protocol']['draws']==1000 and all(r['ci95'][0]>0 for r in boot['auroc'])
    for name in ['main','supplement']:
        log_path=D/f'latex/build/{name}.log'
        if not log_path.exists():log_path=D/f'evidence/latex_logs/{name}.log'
        log=log_path.read_text();assert 'Overfull' not in log and 'undefined references' not in log
    review=dict(status='PASS',report_pages=2,latex_compiled=True,latex_editable_tables=5,main_slides=6,backup_slides=3,total_slide_pages=9,target_seconds=300,spoken_words=spec['script_words'],native_ppt_tables=native_tables,latex_cropped_ppt_tables=3,rendered_text_complete=True,slide_shapes_within_bounds=True,all_four_pairs_improve_for_each_score=True,displayed_scores=["msp","energy"],cross_score_comparisons=False,displayed_distribution_scores=["msp"],energy_histogram_presented=False,all_histogram_observations_included=True,bootstrap_draws=1000,bootstrap_scope='test-image sampling only, conditional on one trained seed',more_training_required_for_stated_course_scope=False,remaining_team_actions=['rehearse actual delivery in 4–6 minutes','submit before actual course deadline'],reproducibility='final score checks, focused tests, selection locks and archive manifest supplied')
    test_log=(R/'logs/final_focused_tests.log').read_text();match=re.search(r'Ran (\d+) tests',test_log);assert match and '\nOK' in test_log and 'FAILED' not in test_log;skipped=re.search(r'OK \(skipped=(\d+)\)',test_log);skip_count=int(skipped.group(1)) if skipped else 0;review['focused_tests_passed']=int(match.group(1))-skip_count;review['focused_tests_skipped']=skip_count;review['training_seed']=42
    integrity=json.load(open(R/'data_integrity.json'));assert integrity['status']=='PASS';review['source_data_sha256_verified_files']=len(integrity['verified_files'])
    (D/'final_review.json').write_text(json.dumps(review,indent=2));(R/'final_review.json').write_text(json.dumps(review,indent=2))
    guide='''# 最终交付：先读这个文件

本地完整包的材料位于 `deliverables/oe_final/`；仓库浏览时，同一材料目录对应 `reports/final/`。

主结论：从头联合 OE 在 CIFAR-10 / CIFAR-100 的 SVHN、DTD 四组测试上，MSP和Energy的同分数比较均提高AUROC、降低FPR95；ID 准确率分别下降 0.35 / 1.03 个百分点。主表分为MSP和Energy两块；只在同一种分数内部比较CE与OE。

## 文件怎么用

- 正式提交：`deliverables/oe_final/Final_Report_OE.pdf`，LaTeX 编译，严格两页。
- 报告编辑：`deliverables/oe_final/latex/main.tex`。把整个 latex 文件夹上传 Overleaf，编译器选 pdfLaTeX；`tables/` 里是可编辑三线表。`supplement.tex` 是独立补充材料，不计入两页正式稿，勿与正文合并提交。
- 正式汇报：`deliverables/oe_final/Final_Presentation_OE.pptx`；同名 PDF 用于预览或备用。白底、黑字、少量红色强调，采用 Nature-inspired 研究汇报版式，非官方 Nature 模板。
- 主讲只用前六页，目标五分钟。第7–9页为收敛、权重选择、MSP bootstrap 问答备份，不放进五分钟主讲。
- `5分钟英文讲稿.md` / `5分钟逐页讲稿.docx` / `中文逐页提示.md` 用于排练；`答辩问答.md` 用于准备提问。
- `Supplement_OE.pdf`、`evidence/`、`all_results.csv` 提供补充证据。图见 `figures/`，PNG 便于编辑，PDF 便于矢量排版。

## 是否还需要补实验

按本次已声明的本科课程范围，无需再训练或增加方法。现有证据包括：两项任务的收敛 CE、每批都含 OE 的从头联合模型、MSP与Energy各自同分数下的四组完整测试、分类代价、示例、MSP分布（暂不展示Energy直方图）、ID UMAP、失败权重记录和复现证据。新增的 1,000 次成对 bootstrap 中，四组 AUROC 增量的95%区间均高于0。它只检查固定模型下图片抽样的稳定性，不能替代多随机种子。

若要宣称跨训练seed稳定、推广到更多未知域，仍需多seed和新的OOD数据；本次报告明确不作这些主张。不应为追求更好数字继续使用已观察的测试集选配置。

## 对照老师的要求

| 要求 | 本次交付 | 核查结论 |
|---|---|---|
| 4–6分钟，约5分钟 | 六页主讲，300秒安排，约SCRIPTWORDS词 | 脚本设计满足；实际时长需排练确认 |
| 最多两页报告 | LaTeX正式PDF | 已编译并确认两页 |
| 可复现代码仓库链接 | 正式报告、末页PPT、README | 已提供最终分支链接 |
| 讲完整项目 | 问题→早期困难→修正→OE→结果 | 主讲第1–6页覆盖 |
| 困难和解决办法 | 过滤bug、短基线、ID–OOD权衡 | 第6页及报告第5节 |
| 分享学到什么 | 检查数据、强基线、统一分数、如实报告代价 | 第6页及讲稿 |
| 完成工作的证据 | 指标、训练与选择记录、预测、权重、代码、图 | 完整包附SHA256清单 |
| 按时提交 | 小组按课程实际截止时间提交 | 不能由文件生成替代 |

评分中的报告质量、展示质量和项目整体水平最终由老师判断；此核对只确认要求覆盖，不承诺分数。

## 必须讲准确的细节

1. FPR95按原文OOD正类：约95%异常召回时，正常样本的误报率。旧报告的ID召回95%是另一口径，不能直接比较旧FPR数值。
2. 演示阈值则由ID校准集设置、目标保留95%正常样本。它与主表FPR95不是同一操作点。
3. C10 / C100最终OE权重为0.5 / 0.02。C100大权重不能满足开发准确率约束，所以按验证结果降低权重；未按每个测试集单独挑模型。
4. C100开发约束是下降不超过1个百分点，最终测试实际下降1.03个百分点，两个数据集的差异要如实说明。
5. C10运行120轮通过平台检查，但按预先规定的验证规则选中第80轮；C100选中第120轮。完成收敛检查与回选验证最佳checkpoint是两个步骤。
6. 主表同时列出MSP与Energy，每块只比该分数下的CE/OE；暂不展示Energy直方图。Energy置信度采用-E=logsumexp(logits)，T=1。无KNN、Fashion-MNIST主结果。
7. UMAP保留全部样本和原坐标，颜色只表示真实类别；不能用二维簇距离证明OOD提升。
8. 一个seed，两个历史OOD基准，不声称新算法、SOTA或完整复现原论文最优数值。

## 本地复核与重建

在解压后的项目根目录执行：

```bash
pip install -r requirements-check.txt
python -m src.oe_verify_scores
```

此命令无需GPU、数据或权重。从零准备实验数据执行 `python -m src.oe_fetch_data`；数据版本、格式与SHA256均固定。训练和图表重建见 `README_OE_FINAL.md`。完整包含四个最终权重、原始logits、UMAP缓存和固定划分，不含原始数据集及全部中间checkpoint。

完整材料重建：安装Python依赖、TeX Live（含latex-extra）及LibreOffice后运行 `python -m src.oe_finalize`。编辑报告只需Overleaf/pdfLaTeX，不需要训练环境。版本和校验见 `SHA256_MANIFEST.json`、`publication_receipt.json` 及包外SHA256记录。
'''
    guide=guide.replace('SCRIPTWORDS',str(spec['script_words']))
    (D/'交付说明与要求核对.md').write_text(guide);Path('START_HERE.md').write_text(guide)
    qa=D/'答辩问答.md';base=qa.read_text() if qa.exists() else ''
    marker='## 为什么CIFAR-100用0.02而不是0.5？'
    if marker not in base:
        base+='''\n\n## 为什么CIFAR-100用0.02而不是0.5？\n0.5与0.1的最佳开发准确率分别约73.23%和75.30%，无法满足相对于收敛CE 76.97%下降不超过1个百分点的约束。0.02满足，再按辅助验证MSP AUROC选epoch。权重是验证适配，不是新算法，也不是按SVHN/DTD分别选。\n\n## 为什么训练120轮，却选第80轮？\n运行完整日程和低学习率平台检查是为了核实训练状态；最终checkpoint则按提前规定的验证规则回选。C10第80轮在准确率门槛内且辅助验证MSP AUROC更高，所以选中它。并不是第120轮一定最好。\n\n## 为什么CIFAR-100测试下降1.03，而约束是1个百分点？\n约束施加在开发集，开发准确率为76.97%→76.00%，下降约0.97个百分点；测试准确率为76.69%→75.66%，实际下降1.03个百分点。开发约束不是测试保证，不能把测试值改成1个百分点以内。\n\n## 新补充的bootstrap能证明什么？\n在同一组已训练模型上，成对重采样测试图片，检查AUROC差值对图片抽样是否敏感。1,000次抽样得到的四个95%区间均高于0。它不包括训练随机性的变化，不能替代多seed，也不能证明所有未知域都有效。\n\n## 为什么不继续加入ReAct等方法？\n本项目目标是研究和适配OE，现有四组统一评分结果已达到预期，且分类代价较小。加入更多方法会扩大范围；若要进一步加强结论，优先考虑多seed和全新的OOD域，而不是在已观察测试上继续挑配置。\n'''
    base=base.replace('为什么坚持统一MSP？','为什么必须同分数比较？')
    if '## Energy是否又训练了新模型？' not in base:base+='\n\n## Energy是否又训练了新模型？\n没有。本次CE和OE检查点保持不变，MSP与Energy都由同一模型的已保存logits计算；模型选择仍按原辅助验证MSP规则，未按新的测试分数重新挑模型。Energy置信度用-E=logsumexp(logits)，T=1，方向越大越像ID。\n'
    base=base.replace('Energy可以另做一张Baseline+Energy与OE+Energy的对照，但不能与MSP混在同一结论中。','主表已加入独立Energy区块，同时比较Baseline+Energy与OE+Energy；任何结论都只在同分数内部形成。')
    qa.write_text(base)
    doc=Document();doc.add_heading('最终汇报：中文说明与答辩',0)
    for file in [D/'中文逐页提示.md',qa]:
        for para in file.read_text().split('\n\n'):
            if para.startswith('#'):doc.add_heading(para.lstrip('# '),2)
            elif para.strip():doc.add_paragraph(para)
    doc.save(D/'中文讲稿与答辩.docx')
    print(json.dumps(review,indent=2))
if __name__=='__main__':main()
