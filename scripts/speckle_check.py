#!/usr/bin/env python3
"""Where do the far label specks come from, and which post-processing removes them?

    python scripts/speckle_check.py out/AW177 out/AW189 out/AW202 \
        --seg docker=/data/docker/{name}_seg.nii.gz --seg legacy=/data/legacy/{name}/FinalResult/{name}_seg.nii.gz

Each positional argument is a slantpy subject folder, <output>/<name>, holding
orig_target.nii.gz (slantpy's copy of the input T1; only its grid is used),
MNI-registration/target_MNI_aff.mtx and target_processed_seg.nii.gz. From
those files alone it rebuilds the native-space result with several
post-processing variants (seconds each, no network rerun), and counts
26-connected components per region in:

  mni                 the fused network labels in MNI space, before anything else
  mni+despeckle       the same after removing far islands
  linear / gaussian / nearest            --postproc direct with that --interp
  despeckle+linear / despeckle+gaussian  the same after --despeckle
  any --seg NAME=PATH you add ({name} is replaced by the folder name)

A "far speck" is a component more than --far-mm (default 5 mm) from the
region's largest component, as in the speckle analysis it answers.
Variants are written to <subject>/speckle_check/; a per-label CSV goes next to
the first subject folder.
"""
import argparse
import csv
import glob
import os
import re
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from slantpy.despeckle import EXEMPT_LABELS, despeckle, speck_stats  # noqa: E402
from slantpy.labels import LABEL_NAMES, LABELS  # noqa: E402
from slantpy.postprocess import direct_to_native  # noqa: E402

FOCUS = ("Right AOrG", "Left SMC", "Left MFG", "Left SMG", "Left FRP", "Right TrIFG")


def load(path):
    img = nib.load(path)
    return np.rint(np.asanyarray(img.dataobj)).astype(np.int32), img.header.get_zooms()[:3]


def build_variants(sub, far_mm, t1=None):
    out_dir = os.path.join(sub, "speckle_check")
    if t1 is None:
        found = sorted(glob.glob(os.path.join(sub, "orig_target.nii*")))
        if not found:
            sys.exit("%s: no orig_target.nii.gz (folders from slantpy versions before 10 Nov 2026 "
                     "lack it). Pass the original T1 with --t1, e.g. --t1 /data/{name}/t1.nii.gz" % sub)
        t1 = found[0]
    aff = os.path.join(sub, "MNI-registration", "target_MNI_aff.mtx")
    mni = os.path.join(sub, "target_processed_seg.nii.gz")
    for f in (t1, aff, mni):
        if not os.path.exists(f):
            sys.exit("%s: missing %s; is this a slantpy subject folder?" % (sub, f))
    os.makedirs(out_dir, exist_ok=True)
    clean = os.path.join(out_dir, "mni_despeckled.nii.gz")
    if not os.path.exists(clean):
        img = nib.load(mni)
        seg, removed = despeckle(np.asanyarray(img.dataobj), img.header.get_zooms()[:3], far_mm=far_mm)
        nib.save(nib.Nifti1Image(seg.astype(np.uint8), img.affine, img.header), clean)
    files = {"mni": mni, "mni+despeckle": clean}
    for src_name, src in (("", mni), ("despeckle+", clean)):
        for interp in ("linear", "gaussian") + (("nearest",) if not src_name else ()):
            f = os.path.join(out_dir, "%s%s.nii.gz" % (src_name.replace("+", "_"), interp))
            if not os.path.exists(f):
                direct_to_native(src, aff, t1, f, mode=interp)
            files[src_name + interp] = f
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subjects", nargs="+", help="slantpy subject folders")
    ap.add_argument("--seg", action="append", default=[], metavar="NAME=PATH",
                    help="another native-space segmentation to include; {name} = folder name")
    ap.add_argument("--t1", default=None, metavar="PATH",
                    help="original T1, only needed if a folder has no orig_target.nii.gz; "
                         "{name} = folder name. Only its grid is used.")
    ap.add_argument("--name-pattern", default=None, metavar="REGEX",
                    help="take {name} from the part of the folder name matching REGEX instead of the "
                         "whole name, e.g. 'sub-[^_]+' turns sub-AW177_space-ACPC_desc-preproc_T1w "
                         "into sub-AW177. With a group in the pattern, the group is used.")
    ap.add_argument("--far-mm", type=float, default=5.0)
    a = ap.parse_args()

    focus = {}
    for lab, nm in zip(LABELS, LABEL_NAMES):
        for f in FOCUS:
            if nm.startswith(f + " "):
                focus[lab] = f
    rows, order = [], []
    for sub in a.subjects:
        sub = os.path.abspath(sub.rstrip("/"))
        name = os.path.basename(sub)
        if a.name_pattern:
            m = re.search(a.name_pattern, name)
            if not m:
                sys.exit("--name-pattern %r does not match folder name %s" % (a.name_pattern, name))
            name = m.group(1) if m.groups() else m.group(0)
        print("[%s] building variants" % name, flush=True)
        files = build_variants(sub, a.far_mm, a.t1.replace("{name}", name) if a.t1 else None)
        for item in a.seg:
            key, path = item.split("=", 1)
            path = path.replace("{name}", name)
            if os.path.exists(path):
                files[key] = path
            else:
                print("  %s: not found, skipped (%s)" % (key, path))
        for variant, f in files.items():
            if variant not in order:
                order.append(variant)
            seg, zooms = load(f)
            for r in speck_stats(seg, zooms, a.far_mm):
                r.update(subject=name, variant=variant)
                rows.append(r)

    csv_file = os.path.join(os.path.dirname(os.path.abspath(a.subjects[0].rstrip("/"))), "speckle_check.csv")
    keys = ["subject", "variant", "label", "name", "components", "voxels", "outside_fraction",
            "far_components", "far_voxels", "max_distance_mm"]
    with open(csv_file, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows({k: r[k] for k in keys} for r in rows)

    n_sub = len(a.subjects)
    print("\nAll regions except ventricles and white matter, %d subject(s); far = more than %g mm"
          % (n_sub, a.far_mm))
    print("%-22s %9s %13s %11s %13s %12s" % ("variant", "median", "regions with", "far voxels", "max far",
                                             "outside"))
    print("%-22s %9s %13s %11s %13s %12s" % ("", "pieces", "a far speck", "per subject", "distance mm",
                                             "largest, %"))
    for v in order:
        rr = [r for r in rows if r["variant"] == v and r["label"] not in EXEMPT_LABELS]
        if not rr:
            continue
        subs = len({r["subject"] for r in rr})
        print("%-22s %9.0f %12.0f%% %11.0f %13.0f %12.2f" % (
            v, np.median([r["components"] for r in rr]),
            100.0 * np.mean([r["far_components"] > 0 for r in rr]),
            sum(r["far_voxels"] for r in rr) / subs,
            max(r["max_distance_mm"] if r["far_components"] else 0 for r in rr),
            100.0 * np.median([r["outside_fraction"] for r in rr])))

    if focus:
        print("\nRegions from the analysis: median over subjects of pieces / far voxels")
        print("%-22s" % "variant" + "".join("%13s" % f for f in focus.values()))
        for v in order:
            cells = []
            for lab in focus:
                rr = [r for r in rows if r["variant"] == v and r["label"] == lab]
                cells.append("%5.0f / %-5.0f" % (np.median([r["components"] for r in rr]),
                                                 np.median([r["far_voxels"] for r in rr])) if rr else "-")
            print("%-22s" % v + "".join("%13s" % c for c in cells))
    print("\nper-label table: %s" % csv_file)


if __name__ == "__main__":
    main()
