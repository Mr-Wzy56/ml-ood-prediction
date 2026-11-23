"""Generate tables and exportable figures from frozen Pre3 evaluation artifacts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.pre3_common import ROOT, score

OUT = Path('deliverables/pre3')
FIG = OUT / 'figures'
LABEL = {'pre2_baseline': 'Pre2 Standard', 'pre2_ft': 'Pre2 Energy FT', 'ce_control': 'CE +5 epochs',
         'energy_sequential': 'Energy / sequential BN', 'energy_frozen': 'Energy / frozen BN',
         'oe_w010': 'OE (weight 0.1)', 'oe_w050': 'OE (weight 0.5)'}
plt.rcdefaults()
plt.rcParams.update({'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def save(fig, name):
    fig.savefig(FIG / f'{name}.png', dpi=140)
    fig.savefig(FIG / f'{name}.pdf')
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    results = json.loads((ROOT / 'evaluation_summary.json').read_text())
    lock = json.loads((ROOT / 'selection_lock.json').read_text())
    locked = lock['selected']
    selected_scores = lock['selected_scores']
    lookup = {(r['task'], r['model']): r for r in results}
    rows = []
    for r in results:
        for method in ['msp', 'energy']:
            row = dict(task=r['task'], model=r['model'], label=LABEL[r['model']], method=method,
                       selected=r['model']==locked[r['task']] and method==selected_scores[r['task']], accuracy=r['id_raw']['accuracy'],
                       ece=r['id_raw']['ece'], calibrated_ece=r['id_calibrated']['ece'],
                       nll=r['id_raw']['nll'], calibrated_nll=r['id_calibrated']['nll'],
                       temperature=r['calibration']['temperature'],
                       **r['id_raw'][method], **r['selective'][method])
            for ood in ['svhn', 'dtd']:
                row.update({f'{ood}_{k}':v for k,v in r['ood'][ood][method].items()})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'all_results.csv', index=False, encoding='utf-8-sig')
    df.to_csv(ROOT / 'results_summary.csv', index=False)
    table = ['# 第三阶段完整实测结果', '', '原始 logits；AUROC/AUPR 为 ID-positive；accuracy/AUROC 越高越好，ECE/AURC/FPR95/risk 越低越好。', '',
             '每个 ID 任务分别选择方法；选择在测试之前完成。所有新实验为 seed=42、额外 5 epoch。所有新旧 checkpoint 均以本轮统一设置重评；C100 baseline accuracy=72.08%，旧设置可复现72.05%，3个边界样本的数值差异见 numerical_audit.json。']
    for task in ['cifar10', 'cifar100']:
        table += ['', f'## {task.upper()}', '',
                  '| 模型 | 分数 | Accuracy% ↑ | ECE ↓ | AURC ↓ | Risk@95% ↓ | SVHN AUROC ↑ | SVHN FPR95 ↓ | DTD AUROC ↑ | DTD FPR95 ↓ |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for row in rows:
            if row['task'] != task:
                continue
            table.append(f"| {row['label']}{'（开发集选定）' if row['selected'] else ''} | {row['method']} | {100*row['accuracy']:.2f} | {row['ece']:.4f} | {row['aurc']:.5f} | {row['risk95']:.4f} | {row['svhn_auroc_id_positive']:.4f} | {row['svhn_fpr95_ood']:.4f} | {row['dtd_auroc_id_positive']:.4f} | {row['dtd_fpr95_ood']:.4f} |")
    table += ['', 'Risk@95% 使用相同测试覆盖率的排序曲线，仅用于评估。实际部署阈值来自 2,000 张 ID calibration，实际 test coverage 和 OOD acceptance rate 另见 CSV。',
              '温度校准仅针对分类概率，未用于本表 OOD 分数。新旧 ECE 都使用 15 个等宽 bin。',
              '完整 AURC 是全部 k=1..N 的 top-k risk 均值；同分按测试集原始顺序稳定排序。']
    (OUT / '完整结果表.md').write_text('\n'.join(table), encoding='utf-8')

    # Match the four figure families and visual defaults of Pre2.
    tasks = ['cifar10', 'cifar100']
    fig, axes = plt.subplots(2, 4, figsize=(20, 7))
    for i, task in enumerate(tasks):
        panels = [('pre2_baseline', 'msp'), ('pre2_baseline', 'energy'),
                  (locked[task], 'msp'), (locked[task], 'energy')]
        for k, (name, method) in enumerate(panels):
            ax = axes[i, k]
            z = np.load(ROOT / 'evaluation' / f'{task}-{name}' / 'logits.npz')
            series = [score(z[key], method) for key in ['id_logits', 'svhn_logits', 'dtd_logits']]
            bins = (np.linspace(min(x.min() for x in series), max(x.max() for x in series), 70)
                    if method == 'energy' else np.linspace(0, 1, 70))
            for values, label in zip(series, ['ID test', 'SVHN', 'DTD']):
                ax.hist(values, bins=bins, alpha=.6, density=True, label=label)
            model_label = 'Standard' if name == 'pre2_baseline' else 'OOD-aware(OE-FT)'
            ax.set_title(f"{task} {model_label} + {'MSP' if method == 'msp' else 'Energy'}", fontsize=10)
            if k == 0:
                ax.set_ylabel('density')
            if i == 1:
                ax.set_xlabel('energy score' if method == 'energy' else 'MSP')
            if i == 0 and k == 0:
                ax.legend(fontsize=8)
    fig.suptitle('Confidence score distributions (higher = more ID-like)', fontsize=13)
    fig.tight_layout()
    save(fig, 'score_distributions')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, task in enumerate(tasks):
        curves = [('pre2_baseline', 'msp', 'Standard+MSP'),
                  ('pre2_baseline', 'energy', 'Standard+Energy'),
                  (locked[task], 'msp', 'OOD-aware(OE-FT)+MSP')]
        for name, method, label in curves:
            rc = np.loadtxt(ROOT / 'evaluation' / f'{task}-{name}' / f'risk_coverage_{method}.csv',
                            delimiter=',', skiprows=1)
            idx = np.ceil(np.linspace(.01, 1., 101) * len(rc)).astype(int) - 1
            axes[i].plot(rc[idx, 0], rc[idx, 1], label=label, linewidth=1.6)
        axes[i].set_title(task.upper())
        axes[i].set_xlabel('coverage')
        axes[i].set_ylabel('selective risk')
        axes[i].grid(alpha=.3)
        axes[i].legend(fontsize=8)
    fig.suptitle('Risk-coverage curves on ID official test', fontsize=13)
    fig.tight_layout()
    save(fig, 'risk_coverage')

    # All three new histories use the same 3000-image development set.
    # Do not join them to old 5000-image validation histories as one metric.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, task in enumerate(tasks):
        curves = [('ce_control', 'Standard(CE-FT)'), ('energy_frozen', 'Energy-aware(FT, frozen BN)'),
                  (locked[task], 'OOD-aware(OE-FT, w=0.5)')]
        for name, label in curves:
            history = json.loads((ROOT / f'{task}-{name}' / 'history.json').read_text())['history']
            axes[i].plot([20 + r['epoch'] for r in history], [r['dev']['accuracy'] for r in history],
                         marker='o', markersize=3, label=label, linewidth=1.6)
        axes[i].axvline(20.5, color='gray', linestyle=':', linewidth=1)
        axes[i].set_title(task.upper())
        axes[i].set_xlabel('epoch (FT starts after baseline epoch 20)')
        axes[i].set_ylabel('validation accuracy (ID development, n=3000)')
        axes[i].set_xticks(range(21, 26))
        axes[i].grid(alpha=.3)
        axes[i].legend(fontsize=8)
    fig.suptitle('Training and fine-tuning curves (seed 42)', fontsize=13)
    fig.tight_layout()
    save(fig, 'training_curves')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    legend_handles, legend_labels = [], []
    for i, task in enumerate(tasks):
        weights, accuracies, svhn, dtd = [], [], [], []
        for name, weight in [('oe_w010', .1), ('oe_w050', .5)]:
            history = json.loads((ROOT / f'{task}-{name}' / 'history.json').read_text())['history']
            weights.append(weight)
            accuracies.append(history[-1]['dev']['accuracy'])
            result = lookup[task, name]
            svhn.append(result['ood']['svhn']['msp']['auroc_id_positive'])
            dtd.append(result['ood']['dtd']['msp']['auroc_id_positive'])
        ax = axes[i]
        ax.plot(weights, accuracies, marker='o', color='tab:blue', label='val accuracy (ID dev)')
        ax.axhline(lock['baseline_development'][task]['accuracy'], color='tab:blue', linestyle=':', linewidth=1)
        ax.set_xscale('log')
        ax.set_xlabel('oe_weight (fine-tune)')
        ax.set_ylabel('val accuracy', color='tab:blue')
        ax.tick_params(axis='y', labelcolor='tab:blue')
        ax2 = ax.twinx()
        ax2.plot(weights, svhn, marker='s', color='tab:red', label='SVHN AUROC (MSP)')
        ax2.plot(weights, dtd, marker='^', color='tab:orange', label='DTD AUROC (MSP)')
        for dataset, color in [('svhn', 'tab:red'), ('dtd', 'tab:orange')]:
            ax2.axhline(lookup[task, 'pre2_baseline']['ood'][dataset]['msp']['auroc_id_positive'],
                        color=color, linestyle=':', linewidth=1)
        ax2.set_ylabel('OOD AUROC', color='tab:red')
        ax2.tick_params(axis='y', labelcolor='tab:red')
        ax2.margins(y=.13)
        for w, value in zip(weights, svhn):
            ax2.annotate(f'{value:.2f}', (w, value), textcoords='offset points',
                         xytext=(0, 7), fontsize=7, color='tab:red')
        ax.set_title(task.upper())
        if i == 0:
            for a in [ax, ax2]:
                h, l = a.get_legend_handles_labels()
                legend_handles += h
                legend_labels += l
    fig.legend(legend_handles, legend_labels, fontsize=8, loc='lower center', ncol=3,
               bbox_to_anchor=(.5, .005))
    fig.suptitle('OOD-aware (OE) fine-tuning trade-off (dotted = Standard baseline)', fontsize=13)
    fig.tight_layout(rect=(0, .07, 1, 1))
    save(fig, 'finetune_tradeoff')

    # Calibration and BN diagnostic tables.
    cal=[dict(task=r['task'],model=r['model'],temperature=r['calibration']['temperature'],
              ece_before=r['id_raw']['ece'],ece_after=r['id_calibrated']['ece'],
              nll_before=r['id_raw']['nll'],nll_after=r['id_calibrated']['nll']) for r in results]
    pd.DataFrame(cal).to_csv(OUT/'calibration.csv',index=False,encoding='utf-8-sig')
    diag=json.loads((ROOT/'diagnosis.json').read_text())
    pd.DataFrame([dict(task=t,model=n,dev_accuracy_before=r['before']['accuracy'],
                       dev_accuracy_after=r['after']['accuracy'],parameters_unchanged=True)
                  for t,vs in diag.items() for n,r in vs.items()]).to_csv(OUT/'bn_diagnosis.csv',index=False)
    print('Figures and tables written to',OUT)


def torch_softmax(x):
    from scipy.special import softmax
    return softmax(x,axis=1)

if __name__=='__main__':main()
