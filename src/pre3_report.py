"""Build presentation notes and a one-page report from measured, frozen results."""
import json
from pathlib import Path
from html import escape
from docx import Document
from docx.shared import Inches, Pt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from src.pre3_common import ROOT
from src.pre3_figures import LABEL

OUT=Path('deliverables/pre3')


def md_table(rows, headers):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(c) for c in row)+' |' for row in rows])


def main():
    out=OUT;out.mkdir(parents=True,exist_ok=True)
    results=json.loads((ROOT/'evaluation_summary.json').read_text())
    lock=json.loads((ROOT/'selection_lock.json').read_text())
    lookup={(r['task'],r['model']):r for r in results}
    chosen=lock['selected']; scores=lock['selected_scores']
    def row(task,name,method):
        r=lookup[task,name]
        return [task.upper(),LABEL[name]+' + '+method.upper()+('（开发集选定）' if name==chosen[task] and method==scores[task] else ''),f"{r['id_raw']['accuracy']*100:.2f}",
                f"{r['ood']['svhn'][method]['auroc_id_positive']:.4f}",f"{r['ood']['svhn'][method]['fpr95_ood']:.4f}",
                f"{r['ood']['dtd'][method]['auroc_id_positive']:.4f}",f"{r['ood']['dtd'][method]['fpr95_ood']:.4f}"]
    main_rows=[];changes=[]
    for task in ['cifar10','cifar100']:
        for name,method in [('pre2_baseline','msp'),('pre2_baseline','energy'),('pre2_ft','msp'),('ce_control','msp'),('ce_control','energy'),(chosen[task],'msp'),(chosen[task],'energy')]:
            main_rows.append(row(task,name,method))
        r=lookup[task,chosen[task]];b=lookup[task,'pre2_baseline'];c=lookup[task,'ce_control'];m=scores[task]
        parts=[]
        for ood in ['svhn','dtd']:
            parts.append(f"{ood.upper()} AUROC {r['ood'][ood][m]['auroc_id_positive']:.4f}（相对原 Standard+Energy {r['ood'][ood][m]['auroc_id_positive']-b['ood'][ood]['energy']['auroc_id_positive']:+.4f}），FPR95 {r['ood'][ood][m]['fpr95_ood']:.4f}（变化 {r['ood'][ood][m]['fpr95_ood']-b['ood'][ood]['energy']['fpr95_ood']:+.4f}）")
        changes.append(f"- **{task.upper()}：{LABEL[chosen[task]]}+{m.upper()}**。"+'；'.join(parts)+f"。Accuracy {r['id_raw']['accuracy']*100:.2f}%（原模型 {b['id_raw']['accuracy']*100:.2f}%，变化 {(r['id_raw']['accuracy']-b['id_raw']['accuracy'])*100:+.2f} 个百分点）。")
    table=md_table(main_rows,['任务','模型/分数','Accuracy% ↑（辅助）','SVHN AUROC ↑','SVHN FPR95 ↓','DTD AUROC ↑','DTD FPR95 ↓'])
    secondary=[]
    for task in ['cifar10','cifar100']:
        for name in ['pre2_baseline','pre2_ft','ce_control',chosen[task]]:
            r=lookup[task,name]
            secondary.append([task,LABEL[name],f"{r['id_raw']['msp']['aurc']:.5f}",f"{100*r['id_raw']['msp']['risk95']:.2f}%",f"{r['id_raw']['ece']:.4f}",f"{r['id_calibrated']['ece']:.4f}",f"{r['calibration']['temperature']:.3f}"])
    st=md_table(secondary,['任务','模型','MSP AURC ↓','同95%覆盖率risk ↓','原始ECE ↓','校准ECE ↓','T'])
    narrative='''本阶段以 OOD 检测为主任务：AUROC 越高越好，FPR@95%TPR 越低越好。分类 accuracy、校准和选择性预测是辅助结果，负责说明检测收益的代价。以下都是真实实验数字，不是预期目标；单 seed 结果不作统计显著性结论。'''
    text=f'''# 第三阶段结果与汇报说明

{narrative}

## 一、直接用于 PPT 的主结果

**第三阶段的主要正结果来自 CIFAR-10：两个 OOD 测试集的 AUROC 和 FPR95 都优于原 Standard+Energy。CIFAR-100 还没有解决：SVHN 检测改善，DTD 的 FPR95 降低但 AUROC 下降，分类和选择性风险的代价也更大。** 不能宣称两个任务全面胜出；CIFAR-100 的跨分布泛化正是第四阶段的重要问题。

{table}

选择在测试前完成：CIFAR-10 选 {LABEL[chosen['cifar10']]}+{scores['cifar10'].upper()}，CIFAR-100 选 {LABEL[chosen['cifar100']]}+{scores['cifar100'].upper()}。每个任务在 SVHN 和 DTD 上使用同一个选定模型及评分规则，没有按测试集分别挑最好的一列。主表同时列出同一 OE 权重模型的 MSP 与 Energy 两种评分，标注“开发集选定”的行是预先确定的主配置；另一行是完整评分对照，不代表测试后重新选模。

{chr(10).join(changes)}

“比原模型好”应逐项对照表格判断。上表同时保留原 Standard+MSP 和 Standard+Energy，不能只对比较弱的一个分数。更多配置、AUPR、实际覆盖率和实际 OOD 接受率见 `all_results.csv`。本表是全部 checkpoint 的统一重评结果；C100 原 baseline 在当前 batch=256、确定性设置下为 72.08%，使用旧 batch=128、旧 cuDNN 设置可精确复现 72.05%。仅 3 个边界样本的预测变化，属于已复核的数值差异，不算模型提升。

## 二、这次相对第二阶段完成了什么

1. **修复了实际数据过滤错误。** 旧加载器把 `n02094433 # Yorkshire terrier` 整行当类别编号匹配。当前目录和 Pre2 ZIP 归档都能复现“排除 0 类”。新代码先去除注释，再严格检查类别存在，真实排除 C10 的 23 类和 C100 的 39 类。旧报告所述的过滤样本数应更正为“原本计划值”；按归档代码/清单重建，旧辅助加载会保留 100,000 张。checkpoint 本身不能反推出历史完整样本顺序。
2. **补上独立辅助验证。** C10 辅助 train/val 为 71,000/17,500 张，C100 为 64,500/16,000 张，按类别留出；ID 继续 45,000 train，原 5,000 validation 固定拆成 3,000 development 和 2,000 calibration。
3. **实际完成 10 次新训练。** 每个任务都有 CE 控制、Energy 顺序 BN、Energy 冻结 BN、OE λ=0.1、OE λ=0.5。相同起点、5 epoch、lr=0.001，未开启大范围调参。
4. **改进模型选择。** 根据组内最新要求，主指标改为 OOD。所有新模型统一取第 5 epoch，用 ID development 与辅助验证的 AUROC 选模型和 MSP/Energy，FPR95 用于并列比较；accuracy 只作辅助观察。该变更发生在最终测试前，原临时选择结果也保留在审计文件。
5. **增加可核查评估。** 保存完整 logits、标签、配置、划分、校准温度和选模锁；比较完整 AURC、同覆盖率 risk 和 ECE。原评估器的 split seed 读取也已修正。

## 三、实验方案与公平性

- 主干仍为自行训练的 CIFAR ResNet-18。原 20 epoch Standard checkpoint 是共同起点，没有使用外部预训练大模型。
- CE 控制同样额外训练 5 epoch，用来区分“继续训练的收益”和“辅助异常训练的收益”。辅助方法每步多做一次前向，计算量不同，耗时另有记录。
- Energy：`L=CE+0.005*[ReLU(E_in+5)^2+ReLU(-1-E_out)^2]`，`E=-logsumexp(z)`。
- OE：`L=CE+λ*mean_aux[-mean_k log softmax(z)_k]`，促使异常图片不要过度偏向任何已知类别。OE 是 Hendrycks 等人的既有方法，不声称是我们的原创算法。
- frozen BN 只冻结运行统计量，BN 的可学习缩放和平移仍训练。Energy 两种 BN 策略使用相同辅助划分、权重、学习率和轮数。
- 主模型按验证 AUROC 选，而不是按 SVHN/DTD test 选。一个任务只确定一个主评分规则；两种分数仍全部公开。
- 新方法与旧 FT 的差异包含过滤、学习率、训练方式和 checkpoint 规则，不能将总收益全部归因于某一项改动。

## 四、没有隐藏的负结果和代价

{st}

这张辅助表应在 PPT 或答辩备份中保留。OOD 检测是在分辨“正常分布/未知分布”，选择性预测是在正常数据里区分“更可能正确/更可能错误”；两者不是同一任务。即便 OOD 指标改善，risk 曲线也可能变差，不能声称整体可靠性全部提升。

只用正常训练图片重估旧模型的 BN，没有更新任何权重，但开发集精度下降，因此没有采用该操作作为最终改进。具体数字见 `bn_diagnosis.csv`。

温度缩放只在 ID calibration 上拟合；它保持 argmax，所以不提高 accuracy。校准前后 ECE/NLL 单独展示，不借校准后的某个分数替换 OOD 主表。

## 五、图表怎么用

- `figures/score_distributions.png`：沿用第二阶段的 2×4 分布直方图，比较 Standard 与本次 OE 模型的 MSP/Energy；颜色仍为蓝色 ID、橙色 SVHN、绿色 DTD。它帮助解释分离程度，AUROC/FPR95 的定量结论仍使用主表。
- `figures/risk_coverage.png`：沿用左右双面板与蓝/橙/绿三条曲线，分别为 Standard+MSP、Standard+Energy、本次 OE+MSP。纵轴越低越好。
- `figures/training_curves.png`：沿用左右双面板、蓝/橙/绿折线、微调起点虚线。本次统一展示第 21–25 轮 CE、Energy、OE 在相同 3,000 张 ID development 上的准确率；不把旧 5,000 张 validation 的数值拼成同一条曲线。
- `figures/finetune_tradeoff.png`：沿用左右双面板、双纵轴、对数权重横轴和基线虚线。本次横轴是 OE 权重 0.1/0.5，左轴为 ID development accuracy，右轴为 SVHN/DTD 测试 AUROC。两组都训练 5 轮；此图是测试后的描述性展示，未用于重新选模。虚线与旧图一致采用 Standard+MSP，强对照 Standard+Energy 仍完整保留在主表。
- `figures/umap_id.png`：新增 ID 类别可视化。CIFAR-10 的全部 10,000 张测试图片在两个模型中使用相同类别颜色；左为 Standard，右为 OE。UMAP 输入是分类层之前的 512 维特征，不使用标签拟合；标签只负责着色。两边分别降维，不能比较簇的绝对位置或用视觉间距代替准确率。详细参数与讲解见 `UMAP图说明.md`。
- 每张图都有 PDF 版（UMAP 点云在 PDF 中栅格化，文字为矢量）；PPT 可直接用 PNG，打印或排版可用 PDF。

## 六、第三阶段止步于哪里，第四阶段还做什么

这次交付的是小预算、单 seed 的探索性进展，不追求最终结论一次做完。

第四阶段优先：① 将 baseline 充分训练并做公平配套对照；② 至少 3 个训练 seed；③ 冻结方法后增加一个此前未看过的 OOD 测试集；④ 对过滤修复、BN 策略、损失与 margin 做更严格的单变量消融；⑤ 尝试降低检测收益对应的 ID/risk 代价。CIFAR-10-C、演示界面属于有余力再做。

当前 SVHN/DTD 在 Pre2 已评估，不能称本项目首次见到的测试分布；本轮只承诺不根据它们再次调参。新的 auxiliary validation 对从 Standard 开始的新模型独立，但对看过全部 Tiny ImageNet 的旧 FT 不独立，所以不用于替旧 FT 调参。

## 七、验收与文件

- 一页英文报告：`Progress_Report3.pdf` / `.docx`。
- 汇报提纲与答辩：`PPT提纲与讲稿.md`、`老师提问与回答.md`。
- 全部数字：`all_results.csv`、`完整结果表.md`、`calibration.csv`。
- 复现：项目根目录 `README_PRE3.md`、`src/pre3_*.py`、`tests/test_pre3.py`。
- 原始证据：`runs/pre3/` 中的 protocol、selection_lock、history、logits 和 acceptance.json。
- 未自动上传远端仓库；将复现包中的源码同步到现有课程仓库后，再把仓库地址填入最终提交版本。
'''
    (out/'第三阶段结果说明.md').write_text(text,encoding='utf-8')

    outline=f'''# PPT 提纲与讲稿（建议 6–8 分钟，7 页）

## 第 1 页：项目目标与本阶段定位（40 秒）
标题：Teaching an Image Classifier to Know What It Does Not Know
- 正常图片分类，未知图片拒绝。
- 本次以 OOD AUROC/FPR95 为主指标，accuracy 与选择性预测为辅助指标。
讲稿：第二阶段做出了完整流程，但微调的效果不稳定。本次重点是查出实现问题，并在小预算下取得可核查的检测进展。

## 第 2 页：第二阶段的问题与本次诊断（60 秒）
- C10 原 FT 的分类与 OOD 都退步；C100 只有部分 OOD 提升。
- 发现排除清单的行内注释未正确解析，已用归档代码复核和测试修复。
- BN-only 重估没有成功，保留这个负结果。
讲稿：我们发现“清单存在”不等于“加载器真的排除了类别”。这次增加了类别数量和划分的程序检查。

## 第 3 页：新的流程与对照（60 秒）
图示：原 Standard checkpoint → 5 epoch CE / Energy / OE → auxiliary validation 选模型与分数 → ID calibration 选阈值 → SVHN/DTD 一次性统一评估。
- 两个 ID 任务分别建模；辅助验证按类别留出。
- CE 控制也增加 5 epoch。
- 新模型统一取第 5 epoch；测试前冻结选择。
讲稿：我们不把多训练几轮算成方法改进，所以加入相同训练轮数的 CE 控制。

## 第 4 页：OOD 主结果（90 秒）
放下面的 AUROC/FPR95 主表，配 `figures/score_distributions.png`；权重比较可用 `figures/finetune_tradeoff.png`。

{table}

讲稿要点：先分别说 SVHN、DTD 的 AUROC 和 FPR95，再说明相对 Standard+Energy 是否也提高；有退步就明确指出。不能只说“比第二次的失败模型好”。

## 第 5 页：未解决的泛化问题与代价（60 秒）
- CIFAR-100 在辅助验证上进步，并不意味着 DTD 的 AUROC 也进步。本轮已锁定选择，因此不看测试结果后换另一个模型当赢家。
- 这是验证分布与真实异常分布不同带来的局限，也是第四阶段要重点解决的问题。
放 `figures/risk_coverage.png` 或辅助表的一部分。可用 `figures/umap_id.png` 作为备用图解释 ID 内部类别分布，但不能用它证明 OOD 检测提升。
讲稿：OOD 检测不等于 ID 错误识别，因此本次不以 accuracy 或 risk 曲线作为唯一成功标准，但它们的代价必须公开。温度缩放仅做校准，不改变分类结果。

## 第 6 页：我们学到了什么（50 秒）
- 真实数据加载必须验证，不能只依赖文字协议。
- 同一模型的 MSP 和 Energy 排序可能不同，选分数也属于模型选择。
- 分离训练目标、开发选择、校准阈值和最终测试。
- 机制解释需要消融，不能看到能量变窄就宣称原因已经证明。

## 第 7 页：第四阶段计划（40 秒）
- 充分训练的强 baseline 与 3 seeds。
- 新 OOD 测试与更严格消融。
- 尝试降低 ID/risk 代价；可选 corruption 实验。
讲稿：第三阶段已经有完整的新实验、代码修复与对照。最终阶段将把探索性结果变成更稳健的结论。

## 备用页
完整结果表、两种 score、训练配置、BN-only 负结果、数据数量、文献、验收检查。每个组员至少能解释 CE/Energy/OE 三个损失、AUROC/FPR95 的含义以及选择规则。
'''
    (out/'PPT提纲与讲稿.md').write_text(outline,encoding='utf-8')
    qa='''# 老师可能提问与建议回答

## 1. 你们第三次到底有什么新进展？
发现并修复了辅助类别过滤的真实解析问题，增加按类别留出的辅助验证集，完成两个任务共十次受控微调，加入 OE 对照和温度校准，保存原始 logits 并补齐可验收指标。具体检测提升与代价按主表逐项解释。

## 2. 第二次说已过滤，为什么现在说没生效？
第二次我们把人工清单与数据准备统计当成了加载器执行结果。此次单元检查发现行内注释使整行匹配失败；第二阶段 ZIP 中的代码和清单也能复现。我们更正这个描述并保留证据，之后直接校验实际加载的类与样本数。不能说这一个错误已被证明解释了全部性能退化。

## 3. 为什么准确率不再是主要指标？
项目主任务是识别未知输入，因此用 AUROC、FPR95 评估检测能力。分类准确率仍报告，帮助判断是否为了拒绝未知牺牲了正常使用能力。我们没有删除不利的分类结果。

## 4. 如果 risk 曲线没有更好，项目算进步吗？
需要分任务回答：OOD 指标提高可以证明未知分布检测进步，但不能据此说 ID 选择性预测也进步。risk 曲线仍作为辅助结果公开；两者兼顾留给最终阶段。

## 5. AUROC 和 FPR95 各代表什么？
统一为分数越高越像 ID。AUROC 衡量整体阈值范围内的排序区分能力；FPR95 是在接受至少 95% ID 的测试 ROC 操作点，误接受 OOD 的比例。后者越低越好，它关注正常样本高通过率下的异常漏检。

## 6. FPR95 就是实际部署阈值下的错误接受率吗？
不是。FPR95 来自测试 ROC，用于基准比较。我们的实际阈值由 ID calibration 的 5% 分位数决定，再在测试上报告真实 ID coverage 和 OOD acceptance rate，这两组数字分别保存。

## 7. OE 是你们提出的吗？
不是。它来自 Hendrycks 等人的 ICLR 2019 工作。本项目贡献是可复现实现、问题诊断、受控比较和分析，不把现成损失命名成新算法。

## 8. OE 和 Energy 的区别？
Energy 约束 logsumexp 的绝对能量区间；OE 让辅助样本对已知类别输出更均匀的概率。两者都保留正常数据的 CE，目标侧重点不同。给所有 logits 加相同常数时 OE 不变，Energy 会变。

## 9. 为什么冻结 BN？是不是只训练最后一层？
不是。卷积层和分类层继续训练，BN 的 affine 参数也继续训练；只冻结运行均值和方差。这样测试使用的统计不会被辅助异常 batch 持续改变。是否有效以同设置消融为准，不能保证普遍有效。

## 10. BN-only 重估为什么更差？
目前只观察到重估后开发集精度降低，不能凭这一实验断言完整原因。原模型权重与原统计量可能已经耦合；同时改变统计而不调整权重可能产生新的失配。我们把它作为失败诊断，不使用它提升主表。

## 11. 有没有用 SVHN、DTD 调参？
本轮在读取最终测试结果前，按 ID development 和新辅助验证冻结模型、分数与训练轮数。SVHN/DTD 在第二阶段已经看过，所以不能称整个项目未见过这些测试分布。第四阶段会增加一个方法冻结后才评估的新 OOD 集。

## 12. 校准集是否完全独立？
它从第二阶段的 5,000 ID validation 中固定划出。本轮不用于梯度训练，也不用于新方法选择；但第二阶段用过整个 validation，所以不能声称对项目历史完全独立。这个限制已公开。

## 13. 为什么两个任务可以选不同方法或分数？
两个任务本来就是独立分类器。我们对每个任务使用相同的开发选择规则，并在测试前固定一个方法和分数；不会看完 SVHN 选 MSP、看完 DTD 再改 Energy。完整双分数结果仍公开。

## 14. 你们是否只比较了较弱的 baseline？
没有。主表同时给出原 Standard+MSP、Standard+Energy，以及同样额外训练 5 epoch 的 CE 控制。全面表还包含 CE 的两种分数。解释收益时必须说清参照对象。

## 15. 温度缩放提高了什么？
它调整预测概率的可信程度，主要看 ECE/NLL。温度为正，因此类别 argmax 与 accuracy 不变。OOD 主表使用原始 logits，避免把温度调节收益和训练收益混在一起。

## 16. 单个 seed 能证明更好吗？
只能说明这一固定划分和训练随机种子下的实测进展，不能声称统计显著性。第三次是无单独评分的进展汇报，第四次会补至少三个 seed 和更强 baseline。

## 17. 为什么没有把训练直接加到 100 epoch？
先用小预算把实现、划分和指标检查清楚，减少多个变化混杂。更长训练不仅给改进模型，也要给对照相同机会。充分训练与稳定性验证留在最终阶段。

## 18. 这些类别一定没有任何语义重叠吗？
我们修复的是清单能否执行，并按现有人工语义清单排除 23/39 类。语义边界仍有主观性，不能声称数学保证无重叠；未来可进一步审查边界类别。

## 19. 改善是否来自修复过滤，而非 OE？
新旧之间同时改变了多项因素，所以不能把总改善全部归因于 OE。新阶段各辅助方法共享正确过滤和划分；Energy 的两种 BN 策略是更清楚的单变量对照。过滤开/关的严格消融可留到第四阶段。

## 20. 如何证明结果可复现？
提供固定划分、协议、训练日志、模型选择锁、权重哈希、原始 logits、全部结果 CSV 和验收脚本。重算指标不需要重新训练；重新训练需要原 checkpoint 和数据。没有自动把代码上传到远端，提交前需将源码同步到课程仓库。
'''
    qa += """
## 21. 为什么 CIFAR-100 在 DTD 上 FPR95 下降，AUROC 却下降？
AUROC 汇总所有阈值下的排序表现，FPR95 只关注 ID TPR=95% 附近的操作点。ROC 曲线可以交叉，所以一个操作点改善不代表全局排序都改善。我们同时报告两者，不把其中一个当成另一个的替代。

## 22. 辅助验证最好，为什么测试 DTD 反而更差？
辅助验证来自未参与训练的 Tiny ImageNet 类别，但仍与 SVHN/DTD 的分布不同。它可以帮助避免直接用测试集调参，却不保证跨分布的模型排名一致。测试后不重新挑赢家；第四阶段再预先设计更多样的开发验证和新的独立测试。

## 23. 第二次 C100 的 SVHN AUROC 甚至略高于这次，怎么说有进步？
不能说这次 C100 的所有指标都超过第二次。第三阶段的主正结果是 C10；C100 的高通过率操作点 FPR95 改善，但 AUROC 和 ID 代价仍有局限。把问题定位得更清楚、建立公平实验和复现链路也是本次进展，不虚报全面提升。
"""
    qa += """
## 24. UMAP 图画的是什么？是否使用标签让各类分开？
它将 CIFAR-10 全部 10,000 张 ID 测试图片的 512 维分类前特征降到二维。UMAP 拟合不输入标签，真实标签只用于着色；预测错误的样本也保留。两边用相同图片和固定参数，各自拟合，不是监督分类图。

## 25. UMAP 看起来分得更开，就能说明模型更好了吗？
不能。降维会扭曲距离和密度，两个独立布局的簇位置也不对应。它只辅助观察 ID 特征中的类别混合，不是 OOD 测试，也不代替 accuracy、AUROC 或 FPR95。结论仍以已冻结的定量结果为准。
"""
    (out/'老师提问与回答.md').write_text(qa,encoding='utf-8')

    model_cards={}
    for task in ['cifar10','cifar100']:
        name=chosen[task];r=lookup[task,name]
        model_cards[task]=dict(model=name,score=scores[task],epoch=5,
            checkpoint=r['checkpoint'],checkpoint_sha256=r['checkpoint_sha256'],
            raw_score_threshold=r['thresholds'][scores[task]],
            threshold_target_id_coverage=.95,
            classification_temperature=r['calibration']['temperature'],
            score_temperature=1.,id_accuracy=r['id_raw']['accuracy'],
            note='Class temperature is for probability calibration only; raw OOD score uses the original logits. Research benchmark artifact, not a validated deployment model.')
    (out/'selected_models.json').write_text(json.dumps(model_cards,indent=2))

    # English one-page progress report, numbers generated from the same artifacts.
    sections=[]
    sections.append(('Problem and pipeline', 'We study OOD detection with two separately trained CIFAR ResNet-18 classifiers. CIFAR images train classification; filtered Tiny ImageNet supplies auxiliary outliers. A model and MSP/Energy score are selected on development data, an ID calibration split sets the rejection threshold, and SVHN/DTD provide fixed benchmark tests. AUROC and FPR95 are primary; accuracy and selective risk are secondary.'))
    sections.append(('Progress since Milestone 2', 'We found an inline-comment parsing bug in the auxiliary exclusion lists, reproduced it from the archived source, and corrected it. The corrected pools contain 88,500 (C10) and 80,500 (C100) images. We hold out 35/32 auxiliary classes (17,500/16,000 images). ID uses the original 45k training split, with its original 5k holdout split into 3k development and 2k calibration. BN-only recalibration of old models failed and is retained as a negative diagnostic.'))
    sections.append(('Controlled experiments', 'For each task we ran CE-only, Energy with sequential BN, Energy with frozen BN, and OE with weights 0.1/0.5: ten runs total. Each starts from the same task-specific Standard checkpoint and adds five epochs (SGD, lr=0.001). Energy uses weight 0.005 and margins (-5,-1). Following an OOD-first objective, all final comparisons use epoch 5; auxiliary-validation AUROC selects the model and score, with FPR95 as tie-breaker, before final testing.'))
    sections.append(('Results and interpretation', 'CIFAR-10 improves AUROC and FPR95 on both OOD sets over Standard+Energy. CIFAR-100 reduces FPR95, but DTD AUROC deteriorates and classification/selective-risk costs remain substantial. Thus this is detection progress, not an across-the-board reliability win. The table uses raw scores and ID-positive AUROC; both OE scoring rules are shown. * marks the development-selected model/score, not a test-set choice. ID-only temperature calibration is reported separately. All checkpoints are re-evaluated uniformly; tiny numerical differences from Pre2 are documented.'))
    sections.append(('Limitations and final-stage plan', 'This is a single-seed, small-budget progress study. SVHN/DTD and the original ID holdout were already inspected in Milestone 2; this round uses no test-driven retuning. The final stage will add a sufficiently trained baseline, multiple seeds, an additional unseen OOD benchmark, and stricter ablations to reduce the ID/selective-risk cost.'))
    pdfrows=[['Task / model + score','Acc.%','SVHN AUC / FPR','DTD AUC / FPR']]
    for task in ['cifar10','cifar100']:
        for name,m in [('pre2_baseline','energy'),('pre2_ft','msp'),('ce_control','msp'),('ce_control','energy'),(chosen[task],'msp'),(chosen[task],'energy')]:
            r=lookup[task,name]
            pdfrows.append([task.replace('cifar','C')+' '+LABEL[name]+' / '+m.upper()+('*' if name==chosen[task] and m==scores[task] else ''),f"{100*r['id_raw']['accuracy']:.2f}",
                            f"{r['ood']['svhn'][m]['auroc_id_positive']:.3f} / {r['ood']['svhn'][m]['fpr95_ood']:.3f}",
                            f"{r['ood']['dtd'][m]['auroc_id_positive']:.3f} / {r['ood']['dtd'][m]['fpr95_ood']:.3f}"])
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='Compact',fontName='Helvetica',fontSize=9,leading=11,spaceAfter=5))
    styles.add(ParagraphStyle(name='CompactHead',fontName='Helvetica-Bold',fontSize=9.5,leading=11,spaceBefore=5,spaceAfter=3))
    story=[Paragraph('Teaching an Image Classifier to Know What It Does Not Know',ParagraphStyle(name='TitleSmall',fontName='Helvetica-Bold',fontSize=14,leading=17,spaceAfter=4)),
           Paragraph('Progress Report 3 | Zhiyang Wang, Yinfan Chen, Ziyang Xu',styles['Compact'])]
    for i,(head,body) in enumerate(sections):
        story.extend([Paragraph(head,styles['CompactHead']),Paragraph(escape(body),styles['Compact'])])
        if i==3:
            tab=Table(pdfrows,colWidths=[231,45,113,113],repeatRows=1)
            tab.setStyle(TableStyle([('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTNAME',(0,1),(-1,-1),'Helvetica'),
                                    ('FONTSIZE',(0,0),(-1,-1),7.4),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E8EFF6')),
                                    ('BOTTOMPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),4),
                                    ('LINEBELOW',(0,0),(-1,0),.5,colors.grey),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F6F8FA')])]))
            story.append(tab)
    story += [Spacer(1,5),Paragraph('Methods: Liu et al., NeurIPS 2020 (Energy); Hendrycks et al., ICLR 2019 (OE); Guo et al., ICML 2017 (temperature scaling). Code and evidence are supplied in the reproducibility archive; upload the update to the course repository before submission.',ParagraphStyle(name='Small',fontName='Helvetica',fontSize=7.5,leading=9))]
    SimpleDocTemplate(str(out/'Progress_Report3.pdf'),pagesize=A4,rightMargin=46,leftMargin=46,topMargin=33,bottomMargin=30).build(story)
    doc=Document();sec=doc.sections[0];sec.top_margin=Inches(.5);sec.bottom_margin=Inches(.5)
    normal=doc.styles['Normal'];normal.font.name='Calibri';normal.font.size=Pt(9);normal.paragraph_format.space_after=Pt(3)
    doc.add_paragraph('Teaching an Image Classifier to Know What It Does Not Know','Title')
    doc.add_paragraph('Progress Report 3 | Zhiyang Wang, Yinfan Chen, Ziyang Xu')
    for i,(head,body) in enumerate(sections):
        p=doc.add_paragraph();p.add_run(head+'. ').bold=True;p.add_run(body)
        if i==3:
            t=doc.add_table(rows=0,cols=4);t.style='Light Shading Accent 1'
            for vals in pdfrows:
                cells=t.add_row().cells
                for c,v in zip(cells,vals): c.text=v
    doc.add_paragraph('References: Liu et al. (2020); Hendrycks et al. (2019); Guo et al. (2017). Source and evidence: supplied reproducibility archive; repository upload pending.')
    doc.save(out/'Progress_Report3.docx')
    # Editable Chinese companion, preserving all text for local PPT preparation.
    doc=Document();doc.styles['Normal'].font.size=Pt(10)
    for name in ['第三阶段结果说明.md','PPT提纲与讲稿.md','老师提问与回答.md','文献与方法依据.md','UMAP图说明.md']:
        if len(doc.paragraphs)>1:doc.add_page_break()
        for line in (out/name).read_text().splitlines():
            if line.startswith('# '):doc.add_heading(line[2:],0)
            elif line.startswith('## '):doc.add_heading(line[3:],1)
            elif line:doc.add_paragraph(line)
    doc.save(out/'汇报与答辩材料.docx')
    print('Reports generated',out)

if __name__=='__main__':main()
