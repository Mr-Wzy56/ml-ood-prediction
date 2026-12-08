"""Unsupervised UMAP of CIFAR-10 ID features, for qualitative visualization only.

Uses all 10,000 official test images. Labels are never passed to UMAP.
Baseline and selected OE use identical images/settings but independent layouts.
"""
import json
import time
from pathlib import Path
from importlib.metadata import version
import numpy as np
import torch
from torchvision import datasets
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from src.data import transforms_for
from src.pre3_common import ROOT, seed_all, loader, load_model, sha256, write_json

ROOT = Path('runs/oe_scratch')
OUT = Path('deliverables/oe_final')
CACHE = ROOT / 'umap'
PARAMS = dict(n_components=2, n_neighbors=15, min_dist=.1, metric='cosine',
              random_state=42, transform_seed=42, n_jobs=1, n_epochs=500, init='spectral')


@torch.no_grad()
def extract(model, data):
    model.eval()
    features, labels, predictions = [], [], []
    def capture(_module, inputs):
        features.append(inputs[0].detach().cpu().numpy().copy())
    handle = model.fc.register_forward_pre_hook(capture)
    try:
        for x, y in data:
            z = model(x.cuda(non_blocking=True))
            labels.append(y.numpy())
            predictions.append(z.argmax(1).cpu().numpy())
    finally:
        handle.remove()
    return np.concatenate(features), np.concatenate(labels), np.concatenate(predictions)


def main():
    import umap
    seed_all()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    task = 'cifar10'
    lock = json.loads((ROOT / 'selection_lock.json').read_text())
    selected = lock['selected'][task]
    dataset = datasets.CIFAR10('data', train=False, download=False, transform=transforms_for(False))
    data = loader(dataset, batch_size=256)
    methods = [('baseline', 'Converged CE', Path(selected['baseline'])),
               ('oe', 'OE', Path(selected['checkpoint']))]
    # Predeclare parameters before observing any embedding; never optimize for appearance.
    metadata = dict(task=task, split='official ID test', n_images=len(dataset),
                    samples_per_class=1000, classes=dataset.classes,
                    feature_layer='512-dimensional input to ResNet-18 fc, after global average pooling',
                    feature_preprocessing='none; cosine distance in UMAP', umap_parameters=PARAMS,
                    umap_version=version('umap-learn'), numba_version=version('numba'),
                    versions={p: version(p) for p in ['numpy','scipy','scikit-learn','pynndescent','numba','umap-learn','torch','matplotlib']},
                    labels_used_by_umap=False, all_predictions_included=True,
                    layout='independent unsupervised fits; axes/cluster positions are not aligned across panels',
                    purpose='post-hoc qualitative ID class visualization; not model selection or an OOD performance metric',
                    models={})
    write_json(CACHE / 'protocol.json', metadata)
    embeddings = []
    for name, title, checkpoint in methods:
        started = time.time()
        digest = sha256(checkpoint)
        cache = CACHE / f'{task}-{name}.npz'
        meta_path = CACHE / f'{task}-{name}.json'
        if cache.exists() and meta_path.exists():
            saved = json.loads(meta_path.read_text())
            if saved['checkpoint_sha256'] != digest or saved['umap_parameters'] != PARAMS or saved['umap_version'] != version('umap-learn'):
                raise RuntimeError('UMAP cache settings differ; preserve existing artifacts before changing settings.')
            arrays = np.load(cache)
            features, labels, predictions, xy = [arrays[k] for k in ['features', 'labels', 'predictions', 'embedding']]
        else:
            model, _ = load_model(checkpoint)
            features, labels, predictions = extract(model, data)
            del model
            torch.cuda.empty_cache()
            assert features.shape == (10000, 512)
            assert np.isfinite(features).all()
            old = np.load(ROOT / 'evaluation' / f'{task}-{name}' / 'logits.npz')
            np.testing.assert_array_equal(labels, old['id_labels'])
            np.testing.assert_array_equal(predictions, old['id_logits'].argmax(1))
            print(name, 'features extracted', features.shape, 'fitting unsupervised UMAP', flush=True)
            reducer = umap.UMAP(**PARAMS)
            # Intentionally no y argument: class labels color points only.
            xy = reducer.fit_transform(features)
            assert xy.shape == (10000, 2) and np.isfinite(xy).all()
            np.savez_compressed(cache, features=features, labels=labels, predictions=predictions,
                                embedding=xy, sample_index=np.arange(len(labels)))
            saved = dict(checkpoint=str(checkpoint), checkpoint_sha256=digest,
                         umap_parameters=PARAMS, umap_version=version('umap-learn'),
                         accuracy=float((labels == predictions).mean()), seconds=time.time() - started)
            write_json(meta_path, saved)
        np.testing.assert_array_equal(np.bincount(labels), np.full(10, 1000))
        assert sha256(checkpoint) == digest
        embeddings.append((title, labels, predictions, xy))
        metadata['models'][name] = saved
        np.savetxt(CACHE / f'{task}-{name}_coordinates.csv',
                   np.column_stack((np.arange(len(labels)), labels, predictions, labels == predictions, xy)),
                   delimiter=',', header='sample_index,true_class,predicted_class,correct,umap_1,umap_2',
                   comments='', fmt=['%d','%d','%d','%d','%.8f','%.8f'])
        print(name, 'UMAP complete', saved, flush=True)
    np.testing.assert_array_equal(embeddings[0][1], embeddings[1][1])
    plt.rcdefaults()
    plt.rcParams.update({'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = plt.get_cmap('tab10').colors
    # One shared random draw order prevents the same class always being on top.
    order = np.random.default_rng(42).permutation(10000)
    for ax, (title, labels, predictions, xy) in zip(axes, embeddings):
        ax.scatter(xy[order, 0], xy[order, 1], c=np.asarray(colors)[labels[order]],
                   s=4, alpha=.65, linewidths=0, rasterized=True)
        ax.set_title(f'{title} (ID acc. {(labels == predictions).mean():.2%})', fontsize=11)
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal', adjustable='datalim')
    handles = [Line2D([], [], marker='o', linestyle='', color=colors[i], markersize=5, label=label)
               for i, label in enumerate(dataset.classes)]
    fig.legend(handles=handles, loc='lower center', ncol=10, fontsize=10,
               bbox_to_anchor=(.5, .065), handletextpad=.3, columnspacing=1.)
    fig.suptitle('UMAP of CIFAR-10 ID features (colored by true class)', fontsize=13)
    fig.text(.5, .02, 'All 10,000 ID test images | 512-D features | neighbors=15, min_dist=0.1, cosine, seed=42 | independent layouts',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .13, 1, 1))
    (OUT / 'figures').mkdir(exist_ok=True)
    fig.savefig(OUT / 'figures/umap_id.png', dpi=140)
    fig.savefig(OUT / 'figures/umap_id.pdf')
    plt.close(fig)
    metadata['checks'] = dict(all_10000_samples_present=True, all_10_classes_present=True,
                              same_ids_and_labels_in_both_panels=True, predictions_match_saved_evaluation=True,
                              labels_not_passed_to_umap=True, finite_512d_features_and_2d_coordinates=True,
                              checkpoint_hashes_unchanged=True)
    write_json(CACHE / 'metadata.json', metadata)
    write_json(OUT / 'evidence/umap_metadata.json', metadata)
    print('Wrote umap_id.png and umap_id.pdf', flush=True)

if __name__ == '__main__':
    main()
