"""Connected-component statistics and removal of far-away label specks.

SLANT's networks each see one of 27 tiles. In the corners of the MNI volume a
voxel is covered by only one or a few tiles, so a single tile that predicts a
region in the wrong place can win the majority vote there. The result is small
islands of a label far from the region's main body.

``despeckle`` removes such islands in MNI space, before the labels go back to
the original image: per label, every 26-connected component that lies more
than ``far_mm`` from the label's largest component and is smaller than
``max_fraction`` of it is removed, and its voxels get the label of the nearest
voxel that was kept (background included). Labels that are fragmented by
nature (ventricles, white matter) are left alone.
"""
import numpy as np
from scipy import ndimage

from .labels import LABEL_NAMES, LABELS

STRUCT26 = np.ones((3, 3, 3), bool)

# Fragmented by nature: ventricles and white matter.
EXEMPT_LABELS = (4, 11, 44, 45, 49, 50, 51, 52)

_NAMES = dict(zip(LABELS, LABEL_NAMES))


def _bbox_slices(mask, pad=0):
    out = []
    for ax in range(mask.ndim):
        other = tuple(a for a in range(mask.ndim) if a != ax)
        idx = np.flatnonzero(mask.any(axis=other))
        out.append(slice(max(int(idx[0]) - pad, 0), min(int(idx[-1]) + 1 + pad, mask.shape[ax])))
    return tuple(out)


def label_components(seg, label, zooms):
    """Components of one label: list of (voxels, distance in mm from the largest
    component), largest first (distance 0), plus the component image and the
    bounding box it refers to."""
    mask = seg == label
    if not mask.any():
        return [], None, None
    box = _bbox_slices(mask)
    sub = mask[box]
    comp, n = ndimage.label(sub, structure=STRUCT26)
    sizes = np.bincount(comp.ravel())[1:]
    main = int(np.argmax(sizes)) + 1
    if n == 1:
        return [(int(sizes[0]), 0.0)], comp, box
    # distance of every voxel to the main body; all main-body voxels lie inside the box
    dist = ndimage.distance_transform_edt(comp != main, sampling=zooms)
    mind = ndimage.minimum(dist, comp, index=np.arange(1, n + 1))
    order = [main - 1] + [i for i in np.argsort(-sizes) if i != main - 1]
    return [(int(sizes[i]), float(mind[i])) for i in order], comp, box


def speck_stats(seg, zooms, far_mm=5.0, labels=LABELS):
    """Per label: components, voxels outside the largest component, far specks
    (components more than ``far_mm`` from it) and the largest such distance."""
    rows = []
    for lab in labels:
        comps, _, _ = label_components(seg, lab, zooms)
        if not comps:
            continue
        total = sum(c[0] for c in comps)
        far = [c for c in comps[1:] if c[1] > far_mm]
        rows.append({"label": lab, "name": _NAMES.get(lab, str(lab)), "components": len(comps),
                     "voxels": total, "outside_fraction": (total - comps[0][0]) / total,
                     "far_components": len(far), "far_voxels": sum(c[0] for c in far),
                     "max_distance_mm": max((c[1] for c in comps[1:]), default=0.0)})
    return rows


def despeckle(seg, zooms, far_mm=5.0, max_fraction=0.1, exempt=EXEMPT_LABELS):
    """Return (cleaned copy of ``seg``, list of removed components)."""
    seg = np.asarray(seg)
    remove = np.zeros(seg.shape, bool)
    removed = []
    for lab in np.unique(seg):
        lab = int(lab)
        if lab == 0 or lab in exempt:
            continue
        comps, comp, box = label_components(seg, lab, zooms)
        if len(comps) < 2:
            continue
        main_size = comps[0][0]
        sizes = np.bincount(comp.ravel())
        main_id = int(np.argmax(sizes[1:])) + 1
        dist = ndimage.distance_transform_edt(comp != main_id, sampling=zooms)
        n = int(comp.max())
        mind = ndimage.minimum(dist, comp, index=np.arange(1, n + 1))
        drop = [i + 1 for i in range(n) if i + 1 != main_id
                and mind[i] > far_mm and sizes[i + 1] < max_fraction * main_size]
        if not drop:
            continue
        sub = remove[box]
        sub |= np.isin(comp, drop)
        for i in drop:
            removed.append({"label": lab, "name": _NAMES.get(lab, str(lab)),
                            "voxels": int(sizes[i]), "distance_mm": float(mind[i - 1])})
    if not removed:
        return seg.copy(), removed
    # every removed voxel takes the label of the nearest kept voxel
    _, idx = ndimage.distance_transform_edt(remove, sampling=zooms, return_indices=True)
    out = seg.copy()
    out[remove] = seg[tuple(i[remove] for i in idx)]
    return out, removed
