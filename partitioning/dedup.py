"""Near-duplicate detection (APTOS 2019 contains the same fundus photo under
different id_codes, sometimes with different labels).

dHash (difference hash) with a 16x16 grid = 256 bits on the preprocessed image.
Images whose hashes differ in <= `threshold` bits are linked; connected components
= duplicate groups.

Policy:
  * group with one consistent label  -> keep one representative
  * group with conflicting labels    -> drop the whole group (label noise)
  * public (unlabeled) images that duplicate any train image -> dropped from the
    public batch, so no labelled photo leaks into distillation.
"""
from __future__ import annotations

import cv2
import numpy as np


def dhash(images: np.ndarray, size: int = 16) -> np.ndarray:
    """images uint8 [N,H,W,3] -> packed bits uint8 [N, size*size/8]."""
    bits = np.empty((len(images), size * size), dtype=bool)
    for i, im in enumerate(images):
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (size + 1, size),
                       interpolation=cv2.INTER_AREA).astype(np.int16)
        bits[i] = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits, axis=1)


def hamming_to_all(h: np.ndarray, others: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.bitwise_xor(others, h[None]), axis=1).sum(1)


def nearest_distances(hashes: np.ndarray) -> np.ndarray:
    """Distance from each image to its nearest other image (for threshold sanity)."""
    out = np.empty(len(hashes), dtype=np.int64)
    for i in range(len(hashes)):
        d = hamming_to_all(hashes[i], hashes)
        d[i] = 10 ** 6
        out[i] = d.min()
    return out


def duplicate_groups(hashes: np.ndarray, threshold: int) -> list[np.ndarray]:
    n = len(hashes)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n - 1):
        d = hamming_to_all(hashes[i], hashes[i + 1:])
        for j in np.nonzero(d <= threshold)[0] + i + 1:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri
    roots = np.array([find(i) for i in range(n)])
    return [np.nonzero(roots == r)[0] for r in np.unique(roots)]


def dedup_labeled(images: np.ndarray, labels: np.ndarray, threshold: int):
    """Returns (keep_idx, stats)."""
    h = dhash(images)
    nn = nearest_distances(h)
    groups = duplicate_groups(h, threshold)
    keep, n_dup_groups, n_conflict, dropped = [], 0, 0, 0
    for g in groups:
        if len(g) == 1:
            keep.append(g[0])
            continue
        n_dup_groups += 1
        if len(set(labels[g].tolist())) == 1:
            keep.append(g[0])
            dropped += len(g) - 1
        else:
            n_conflict += 1
            dropped += len(g)
    keep = np.sort(np.array(keep, dtype=np.int64))
    hist = np.bincount(np.minimum(nn, 40), minlength=41)
    return keep, {"original": int(len(images)), "kept": int(len(keep)), "dropped": int(dropped),
                  "duplicate_groups": n_dup_groups, "conflicting_label_groups": n_conflict,
                  "threshold_bits": threshold, "hash_bits": int(h.shape[1] * 8),
                  "nearest_distance_hist_0_to_40plus": hist.tolist()}


def drop_overlaps(public_images: np.ndarray, train_images: np.ndarray, threshold: int):
    """Indices of public images that do NOT duplicate any train image."""
    hp, ht = dhash(public_images), dhash(train_images)
    keep = [i for i in range(len(hp)) if hamming_to_all(hp[i], ht).min() > threshold]
    return np.array(keep, dtype=np.int64)
