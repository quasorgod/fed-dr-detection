import numpy as np

from partitioning.dedup import dedup_labeled, dhash, drop_overlaps, hamming_to_all
from partitioning.dirichlet import split_node


def _imgs(n, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (n, 8, 8, 3)).astype(np.uint8)
    return np.stack([np.kron(b, np.ones((8, 8, 1), np.uint8)) for b in base])  # 64x64 blocky


def test_near_duplicates_grouped_and_conflicts_dropped():
    imgs = _imgs(6)
    dup = np.clip(imgs[0].astype(int) + 3, 0, 255).astype(np.uint8)       # near-copy of 0
    dup2 = imgs[1].copy()                                                  # exact copy of 1
    X = np.concatenate([imgs, dup[None], dup2[None]])
    y = np.array([0, 1, 2, 3, 4, 0, 0, 3])   # copy of 0 agrees (0); copy of 1 conflicts (1 vs 3)
    keep, st = dedup_labeled(X, y, threshold=10)
    assert st["duplicate_groups"] == 2 and st["conflicting_label_groups"] == 1
    assert 1 not in keep and 7 not in keep            # conflicting pair dropped entirely
    assert (0 in keep) != (6 in keep)                 # one representative of the agreeing pair
    assert len(keep) == 5


def test_different_images_far_apart():
    h = dhash(_imgs(50))
    d = [hamming_to_all(h[i], np.delete(h, i, 0)).min() for i in range(50)]
    assert min(d) > 10


def test_public_overlap_removed():
    tr = _imgs(5)
    pub = np.concatenate([_imgs(3, seed=9), tr[2:3]])
    assert list(drop_overlaps(pub, tr, 10)) == [0, 1, 2]


def test_split_node_three_way_disjoint(aptos_labels):
    idx = np.arange(len(aptos_labels))
    tr, va, te = split_node(idx, aptos_labels, 0.2, 0.1, 0)
    assert len(set(tr) & set(va)) == len(set(tr) & set(te)) == len(set(va) & set(te)) == 0
    assert len(tr) + len(va) + len(te) == len(idx)
    assert abs(len(te) / len(idx) - 0.2) < 0.01 and abs(len(va) / len(idx) - 0.1) < 0.01
