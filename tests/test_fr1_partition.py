import numpy as np

from partitioning.dirichlet import (dirichlet_partition, heterogeneity_metrics,
                                    make_partitions, stratified_split)


def _split_all(labels, seed=42):
    nodes = dirichlet_partition(labels, 3, 0.5, seed)
    return nodes, [stratified_split(ix, labels, 0.2, seed) for ix in nodes]


def test_tc_fr_1_1_non_iid(aptos_labels):
    nodes, _ = _split_all(aptos_labels)
    m = heterogeneity_metrics(aptos_labels, nodes, 5)
    assert all(v["kl_vs_global"] > 0 for v in m.values())


def test_tc_fr_1_2_integrity(aptos_labels):
    nodes, splits = _split_all(aptos_labels)
    allidx = np.concatenate([np.concatenate([tr, te]) for tr, te in splits])
    assert len(allidx) == 3662 and len(np.unique(allidx)) == 3662
    for (tr, te), ix in zip(splits, nodes):
        assert len(np.intersect1d(tr, te)) == 0
        assert abs(len(te) / len(ix) - 0.2) < 0.03


def test_tc_nfr_6_1_reproducible(aptos_labels):
    a, _ = _split_all(aptos_labels, 42)
    b, _ = _split_all(aptos_labels, 42)
    c, _ = _split_all(aptos_labels, 7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c))
    assert heterogeneity_metrics(aptos_labels, a, 5) == heterogeneity_metrics(aptos_labels, b, 5)


def test_stratify_handles_singleton_class():
    labels = np.array([0] * 20 + [1] * 10 + [3])  # one Severe sample (like Node 1)
    tr, te = stratified_split(np.arange(len(labels)), labels, 0.2, 0)
    assert 30 in tr and len(tr) + len(te) == len(labels)


def test_make_partitions_writes_files(cfg, tmp_path):
    from common.data import load_train_bank
    bank = load_train_bank(cfg)
    parts, metrics = make_partitions(cfg, bank.ids, bank.labels, str(tmp_path / "p"))
    assert (tmp_path / "p" / "partition_assignments.json").exists()
    assert len(parts) == 3 and len(metrics) == 3
