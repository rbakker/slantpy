import os
import subprocess
import sys

import nibabel as nib
import numpy as np
from scipy import ndimage

from slantpy.despeckle import despeckle, speck_stats
from slantpy.labels import LABELS
from slantpy.postprocess import direct_to_native

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AOrG_R = 104          # a cortical label; 105 is Left AOrG
MFG_L = 143


def parcellation(shape=(60, 70, 56), n=24, seed=0):
    """Blobby regions inside an ellipsoid; every region one piece."""
    rng = np.random.default_rng(seed)
    g = np.indices(shape)
    inside = sum(((gi - s / 2) / (s * 0.42)) ** 2 for gi, s in zip(g, shape)) < 1
    seeds = np.argwhere(inside)[rng.choice(int(inside.sum()), n, replace=False)]
    labs = np.array([l for l in LABELS if l not in (44, 45, 4, 11, 49, 50, 51, 52)])[:n]
    _, idx = ndimage.distance_transform_edt(np.ones(shape, bool) & False | ~np.isin(
        np.arange(np.prod(shape)).reshape(shape), np.ravel_multi_index(seeds.T, shape)), return_indices=True)
    nearest = np.ravel_multi_index(tuple(idx), shape)
    lut = dict(zip(np.ravel_multi_index(seeds.T, shape), labs))
    seg = np.vectorize(lut.get)(nearest).astype(np.uint8)
    seg[~inside] = 0
    return seg, labs


def plant(seg, lab, far=True, size=2):
    """Add an island of `lab`: far from its region (inside another region), or a
    legitimate nearby second piece separated by one voxel."""
    region = np.argwhere(seg == lab)
    c = region.mean(0).astype(int)
    if far:
        others = np.argwhere((seg > 0) & (seg != lab))
        d = np.linalg.norm(others - c, axis=1)
        p = others[np.argmax(d)]
        p = p + (np.array(seg.shape) // 2 - p) // 6          # pull a little inwards
    else:
        edge = region[np.argmax(region[:, 0])]
        p = edge + np.array([2, 0, 0])
    sl = tuple(slice(int(x), int(x) + size) for x in p)
    seg[sl] = lab
    return seg


def test_despeckle_removes_far_islands_only():
    seg, labs = parcellation()
    for lab in labs[:6]:
        seg = plant(seg, int(lab), far=True)
    near_lab = int(labs[7])
    seg = plant(seg, near_lab, far=False, size=2)
    before = {r["label"]: r for r in speck_stats(seg, (1, 1, 1))}
    assert sum(before[int(l)]["far_components"] for l in labs[:6]) == 6
    clean, removed = despeckle(seg, (1, 1, 1), far_mm=5)
    after = {r["label"]: r for r in speck_stats(clean, (1, 1, 1))}
    assert len(removed) == 6 and all(r["distance_mm"] > 5 for r in removed)
    assert all(after[int(l)]["far_components"] == 0 for l in labs[:6])
    assert after[near_lab]["components"] == before[near_lab]["components"]      # nearby piece kept
    assert (clean != seg).sum() == sum(r["voxels"] for r in removed)            # nothing else touched
    # removed voxels took the label around them, not background
    assert (clean[(clean != seg)] > 0).all()


def test_far_islands_survive_linear_resampling(tmp_path):
    """The mechanism behind the reported specks: an island that exists in MNI
    space is carried into native space by --interp linear, and is removed
    before resampling by --despeckle."""
    seg, labs = parcellation()
    for lab in labs[:6]:
        seg = plant(seg, int(lab), far=True, size=3)
    A_mni = np.eye(4); A_mni[:3, 3] = -np.array(seg.shape) / 2
    A_nat = np.array([[0, -0.9, 0, 32.], [1.1, 0, 0, -30.], [0, 0, 1.0, -28.], [0, 0, 0, 1]])
    th = 0.12
    aff = np.eye(4)
    aff[:3, :3] = [[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]
    f = lambda n: str(tmp_path / n)
    nib.save(nib.Nifti1Image(seg, A_mni), f("mni.nii.gz"))
    nib.save(nib.Nifti1Image(np.zeros((76, 66, 60), np.int16), A_nat), f("t1.nii.gz"))
    np.savetxt(f("aff.mtx"), aff)
    clean, _ = despeckle(seg, (1, 1, 1), far_mm=5)
    nib.save(nib.Nifti1Image(clean, A_mni), f("clean.nii.gz"))
    far = {}
    for name, src, interp in (("linear", "mni", "linear"), ("gaussian", "mni", "gaussian"),
                              ("despeckle+linear", "clean", "linear")):
        direct_to_native(f(src + ".nii.gz"), f("aff.mtx"), f("t1.nii.gz"), f(name + ".nii.gz"), interp)
        img = nib.load(f(name + ".nii.gz"))
        rows = speck_stats(np.asanyarray(img.dataobj), img.header.get_zooms()[:3])
        far[name] = sum(r["far_components"] for r in rows)
    assert far["linear"] >= 6 and far["despeckle+linear"] == 0, far


def test_speckle_check_script(tmp_path):
    seg, labs = parcellation()
    for lab in labs[:4]:
        seg = plant(seg, int(lab), far=True, size=3)
    sub = tmp_path / "out" / "sub-AW1_space-ACPC_desc-preproc_T1w"
    (sub / "MNI-registration").mkdir(parents=True)
    A = np.eye(4); A[:3, 3] = -np.array(seg.shape) / 2
    nib.save(nib.Nifti1Image(seg, A), str(sub / "target_processed_seg.nii.gz"))
    nib.save(nib.Nifti1Image(seg, A), str(tmp_path / "sub-AW1_seg.nii.gz"))     # found via {name}
    nib.save(nib.Nifti1Image(np.zeros(seg.shape, np.int16), A), str(sub / "orig_target.nii.gz"))
    np.savetxt(str(sub / "MNI-registration" / "target_MNI_aff.mtx"), np.eye(4))
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "speckle_check.py"), str(sub),
                        "--name-pattern", "sub-[^_]+",
                        "--seg", "docker=%s" % (tmp_path / "{name}_seg.nii.gz")],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    print(p.stdout)
    assert p.returncode == 0, p.stdout
    lines = {}
    for l in p.stdout.split("Regions from the analysis")[0].splitlines():
        if l.strip() and l.split()[0] in ("mni", "mni+despeckle", "linear", "despeckle+linear", "docker"):
            lines.setdefault(l.split()[0], l.split())
    assert float(lines["mni+despeckle"][2].rstrip("%")) == 0
    assert float(lines["mni"][2].rstrip("%")) > 0
    assert os.path.exists(str(tmp_path / "out" / "speckle_check.csv"))
    assert "docker" in lines and "not found" not in p.stdout
