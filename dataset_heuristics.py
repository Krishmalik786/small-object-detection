#!/usr/bin/env python3
"""
Dataset heuristics and difficulty tiers for infrared small target detection.

Each target is measured, placed in one of 3 SIZE levels and one of 3 SCR
levels (a 3x3 grid = 9 cells), and the 9 cells are mapped to 3 tiers:
EASY / MEDIUM / HARD.  An image takes the tier of its hardest target.
Images with no target go to a separate NEGATIVE set (never tiered).

Per target : area, bbox, mean/peak intensity, local background mean & std,
             contrast, SCR, peak-SCR, distance to border, distance to the
             nearest other target, size level, SCR level, score, tier.
Per image  : n_targets, tier, hardest-target size/SCR level, tags
             (multi-target, near-border), optional sequence id.

SCR = |mu_target - mu_bg| / max(sigma_bg, min_std)
      mu_bg, sigma_bg come from a ring (gap .. gap+ring px) around the target,
      with all other targets masked out.

Difficulty score = size points + SCR points
      size : Tiny = 2, Small = 1, Extended = 0
      SCR  : Low  = 2, Medium = 1, High   = 0
      score 0-1 -> EASY, 2 -> MEDIUM, 3-4 -> HARD   (3 cells per tier)

Outputs (in --out):
  target_metrics.csv        one row per target
  image_metrics.csv         one row per image (tier, levels, tags)
  tier_summary.csv          images / targets per tier (+ NEGATIVE, UNSCORED)
  grid_images.csv           3x3 size x SCR counts, image level (hardest target)
  grid_targets.csv          3x3 size x SCR counts, target level
  percentiles.csv           p0..p100 of every measured quantity
  threshold_position.csv    which percentile each threshold falls at
  grid_images.png           3x3 heat-map coloured by tier (ready for a slide)
  hist_area.png, hist_scr.png, hist_targets_per_image.png
  lists/tiers/EASY.txt, MEDIUM.txt, HARD.txt, NEGATIVE.txt, UNSCORED.txt
  lists/grid/size_<S>__scr_<C>.txt   (9 files, image names per cell)
  lists/tags/multi_target.txt, near_border.txt
  per_sequence_tiers.csv    only if --seq-regex is given
  missing_masks.txt         images whose mask was not found / unreadable

Usage:
  python dataset_heuristics.py --images path/images --masks path/masks \
      --out heuristics_out
  # SIRST-style masks named <stem>_pixels0.png:
  python dataset_heuristics.py --images imgs --masks masks \
      --mask-suffix _pixels0 --out out
  # change thresholds without editing the code:
  python dataset_heuristics.py ... --size-edges 16 81 --scr-edges 2 5
  # frames named like seq03_000123.png -> per-sequence tier counts:
  python dataset_heuristics.py ... --seq-regex "^(seq\\d+)_"

Install: pip install numpy pandas opencv-python scipy matplotlib
"""
import argparse
import re
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

SIZE_LEVELS = ["Tiny", "Small", "Extended"]     # small area -> hard
SCR_LEVELS = ["Low", "Medium", "High"]          # low SCR   -> hard
SIZE_POINTS = {"Tiny": 2, "Small": 1, "Extended": 0}
SCR_POINTS = {"Low": 2, "Medium": 1, "High": 0}
TIERS = ["EASY", "MEDIUM", "HARD"]


def score_to_tier(score):
    """Map a difficulty score (0..4) to a tier. Edit here to change mapping."""
    if score <= 1:
        return "EASY"
    if score == 2:
        return "MEDIUM"
    return "HARD"


# --------------------------------------------------------------------------
def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def find_mask(img_path, mask_dir, suffix):
    for name in (img_path.stem + suffix, img_path.stem):
        for ext in EXT + tuple(e.upper() for e in EXT):
            p = mask_dir / (name + ext)
            if p.exists():
                return p
    return None


def load_image(path):
    """Keep the native bit depth (8/14/16-bit). Colour -> single channel."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[:, :, :3]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.shape[2] == 3 \
            else img[:, :, 0]
    return img.astype(np.float32)


def load_mask(path, shape):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        return None, False
    if m.ndim == 3:
        m = m.max(axis=2)
    resized = False
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]),
                       interpolation=cv2.INTER_NEAREST)
        resized = True
    thr = m.max() / 2 if m.max() > 1 else 0
    return m > thr, resized


def level(value, edges, names):
    """edges = [e1, e2] -> names[0] if v < e1, names[1] if v < e2, else [2]."""
    if value is None or not np.isfinite(value):
        return None
    if value < edges[0]:
        return names[0]
    if value < edges[1]:
        return names[1]
    return names[2]


def analyze_image(img, mask, gap, ring, min_std):
    H, W = img.shape
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return []
    all_dil = cv2.dilate(mask.astype(np.uint8), disk(gap)) > 0
    cents = np.array(ndi.center_of_mass(mask, lab, range(1, n + 1)))
    rows = []
    pad = gap + ring + 1
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, H)
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, W)
        t = lab[y0:y1, x0:x1] == i
        crop = img[y0:y1, x0:x1]
        excl = all_dil[y0:y1, x0:x1]
        outer = cv2.dilate(t.astype(np.uint8), disk(gap + ring)) > 0
        bg = outer & ~excl
        area = int(t.sum())
        mu_t, peak = float(crop[t].mean()), float(crop[t].max())
        if bg.sum() >= 10:
            mu_b, sd_b = float(crop[bg].mean()), float(crop[bg].std())
            sd_eff = max(sd_b, min_std)
            scr = abs(mu_t - mu_b) / sd_eff
            peak_scr = abs(peak - mu_b) / sd_eff
        else:                      # not enough clean background around it
            mu_b = sd_b = scr = peak_scr = np.nan
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        d_border = min(sl[0].start, sl[1].start, H - sl[0].stop, W - sl[1].stop)
        if n > 1:
            d = np.linalg.norm(cents - cents[i - 1], axis=1)
            d[i - 1] = np.inf
            d_nn = float(d.min())
        else:
            d_nn = np.nan
        rows.append(dict(
            target_id=i, area=area, bbox_w=w, bbox_h=h,
            cy=float(cents[i - 1][0]), cx=float(cents[i - 1][1]),
            mu_t=mu_t, peak=peak, mu_b=mu_b, bg_std=sd_b,
            contrast=mu_t - mu_b if np.isfinite(mu_b) else np.nan,
            scr=scr, peak_scr=peak_scr,
            dist_border=d_border, dist_nearest_target=d_nn,
        ))
    return rows


def write_list(path, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sorted(names)) + ("\n" if len(names) else ""))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--mask-suffix", default="")
    ap.add_argument("--out", default="heuristics_out")
    ap.add_argument("--size-edges", type=float, nargs=2, default=[16, 81],
                    help="area thresholds in px: Tiny < a <= Small < b <= Extended")
    ap.add_argument("--scr-edges", type=float, nargs=2, default=[2, 5],
                    help="SCR thresholds: Low < a <= Medium < b <= High")
    ap.add_argument("--gap", type=int, default=2,
                    help="px skipped around a target before the background ring")
    ap.add_argument("--ring", type=int, default=8, help="background ring width (px)")
    ap.add_argument("--min-std", type=float, default=1.0,
                    help="floor for background std (intensity units) so flat "
                         "backgrounds do not give infinite SCR")
    ap.add_argument("--border-px", type=int, default=5,
                    help="target within this many px of the edge -> near_border tag")
    ap.add_argument("--seq-regex", default=None,
                    help="regex with one group that extracts a sequence/video id "
                         "from the file name, e.g. '^(seq\\d+)_'")
    args = ap.parse_args()

    se, ce = sorted(args.size_edges), sorted(args.scr_edges)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img_dir, mask_dir = Path(args.images), Path(args.masks)
    seq_re = re.compile(args.seq_regex) if args.seq_regex else None

    t_rows, i_rows, missing, resized = [], [], [], []
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in EXT)
    for p in files:
        mp = find_mask(p, mask_dir, args.mask_suffix)
        img = load_image(p) if mp is not None else None
        if img is None:
            missing.append(p.name)
            continue
        m, was_resized = load_mask(mp, img.shape[:2])
        if m is None:
            missing.append(p.name)
            continue
        if was_resized:
            resized.append(p.name)
        seq = None
        if seq_re:
            mm = seq_re.search(p.name)
            seq = mm.group(1) if mm else "unknown"
        rows = analyze_image(img, m, args.gap, args.ring, args.min_std)
        for r in rows:
            r["image"] = p.name
            r["size_level"] = level(r["area"], se, SIZE_LEVELS)
            r["scr_level"] = level(r["scr"], ce, SCR_LEVELS)
            if r["scr_level"] is None:
                r["score"], r["tier"] = np.nan, "UNSCORED"
            else:
                r["score"] = SIZE_POINTS[r["size_level"]] + SCR_POINTS[r["scr_level"]]
                r["tier"] = score_to_tier(r["score"])
            t_rows.append(r)
        i_rows.append(dict(image=p.name, sequence=seq, n_targets=len(rows),
                           img_h=img.shape[0], img_w=img.shape[1],
                           bit_depth_max=float(img.max())))

    if missing:
        write_list(out / "missing_masks.txt", missing)
        print(f"[warn] {len(missing)} images without a readable mask -> missing_masks.txt")
    if resized:
        write_list(out / "resized_masks.txt", resized)
        print(f"[warn] {len(resized)} masks had a different size and were resized")

    T = pd.DataFrame(t_rows)
    I = pd.DataFrame(i_rows)
    if I.empty:
        print("No images analysed. Check --images / --masks / --mask-suffix.")
        return
    if T.empty:
        print("No targets found in any mask.")
        T = pd.DataFrame(columns=["image", "area", "scr", "tier", "score",
                                  "size_level", "scr_level", "dist_border"])

    # ---- image tier = tier of its hardest scored target ---------------------
    def image_summary(g):
        scored = g[g["tier"] != "UNSCORED"]
        if scored.empty:
            return pd.Series(dict(tier="UNSCORED", hard_size=None, hard_scr=None,
                                  max_score=np.nan, n_unscored=len(g),
                                  min_area=g["area"].min(), min_scr=np.nan,
                                  min_dist_border=g["dist_border"].min()))
        h = scored.loc[scored["score"].idxmax()]
        return pd.Series(dict(tier=h["tier"], hard_size=h["size_level"],
                              hard_scr=h["scr_level"], max_score=h["score"],
                              n_unscored=len(g) - len(scored),
                              min_area=g["area"].min(), min_scr=scored["scr"].min(),
                              min_dist_border=g["dist_border"].min()))

    if len(T):
        S = T.groupby("image")[list(T.columns)].apply(image_summary).reset_index()
        I = I.merge(S, on="image", how="left")
    I.loc[I["n_targets"] == 0, "tier"] = "NEGATIVE"
    I["multi_target"] = I["n_targets"] >= 2
    I["near_border"] = I["min_dist_border"].fillna(np.inf) <= args.border_px

    T.to_csv(out / "target_metrics.csv", index=False)
    I.to_csv(out / "image_metrics.csv", index=False)

    # ---- tier summary -------------------------------------------------------
    n_pos = int((I["n_targets"] > 0).sum())
    rows = []
    for tier in TIERS + ["NEGATIVE", "UNSCORED"]:
        sub = I[I["tier"] == tier]
        n_t = int((T["tier"] == tier).sum()) if len(T) else 0
        rows.append(dict(
            tier=tier, images=len(sub),
            pct_of_all_images=round(100 * len(sub) / max(len(I), 1), 2),
            pct_of_target_images=(round(100 * len(sub) / max(n_pos, 1), 2)
                                  if tier in TIERS else None),
            targets_in_tier=n_t,
            multi_target_images=int(sub["multi_target"].sum()),
            near_border_images=int(sub["near_border"].sum())))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "tier_summary.csv", index=False)

    # ---- 3x3 grids ----------------------------------------------------------
    pos = I[I["tier"].isin(TIERS)]
    g_img = pd.crosstab(pd.Categorical(pos["hard_size"], SIZE_LEVELS),
                        pd.Categorical(pos["hard_scr"], SCR_LEVELS),
                        dropna=False).reindex(index=SIZE_LEVELS, columns=SCR_LEVELS,
                                              fill_value=0)
    g_img.index.name, g_img.columns.name = "size", "scr"
    g_img.to_csv(out / "grid_images.csv")
    Ts = T[T["tier"].isin(TIERS)] if len(T) else T
    g_tgt = pd.crosstab(pd.Categorical(Ts["size_level"], SIZE_LEVELS),
                        pd.Categorical(Ts["scr_level"], SCR_LEVELS),
                        dropna=False).reindex(index=SIZE_LEVELS, columns=SCR_LEVELS,
                                              fill_value=0)
    g_tgt.index.name, g_tgt.columns.name = "size", "scr"
    g_tgt.to_csv(out / "grid_targets.csv")

    # ---- lists for manual checking -----------------------------------------
    for tier in TIERS + ["NEGATIVE", "UNSCORED"]:
        write_list(out / "lists" / "tiers" / f"{tier}.txt",
                   list(I.loc[I["tier"] == tier, "image"]))
    for s in SIZE_LEVELS:
        for c in SCR_LEVELS:
            names = pos.loc[(pos["hard_size"] == s) & (pos["hard_scr"] == c), "image"]
            write_list(out / "lists" / "grid" / f"size_{s}__scr_{c}.txt", list(names))
    write_list(out / "lists" / "tags" / "multi_target.txt",
               list(I.loc[I["multi_target"], "image"]))
    write_list(out / "lists" / "tags" / "near_border.txt",
               list(I.loc[I["near_border"], "image"]))

    # ---- percentiles & where the thresholds sit ----------------------------
    qs = [0, 5, 10, 25, 50, 75, 90, 95, 100]
    pc = {}
    if len(T):
        for c in ["area", "scr", "peak_scr", "contrast", "bg_std", "dist_border"]:
            v = pd.to_numeric(T[c], errors="coerce").dropna()
            if len(v):
                pc[f"target:{c}"] = np.percentile(v, qs)
    pc["image:n_targets(all images)"] = np.percentile(I["n_targets"], qs)
    pd.DataFrame(pc, index=[f"p{q}" for q in qs]).T.round(3).to_csv(
        out / "percentiles.csv")
    tp = []
    if len(T):
        a = T["area"].dropna()
        s = pd.to_numeric(T["scr"], errors="coerce").dropna()
        for e in se:
            tp.append(dict(quantity="area", threshold=e,
                           pct_targets_below=round(100 * (a < e).mean(), 2)))
        for e in ce:
            tp.append(dict(quantity="scr", threshold=e,
                           pct_targets_below=round(100 * (s < e).mean(), 2)
                           if len(s) else None))
    pd.DataFrame(tp).to_csv(out / "threshold_position.csv", index=False)

    # ---- per-sequence tier counts (for a leak-free split by sequence) -------
    if seq_re:
        pd.crosstab(I["sequence"], I["tier"]).reindex(
            columns=TIERS + ["NEGATIVE", "UNSCORED"], fill_value=0).to_csv(
            out / "per_sequence_tiers.csv")

    # ---- figures ------------------------------------------------------------
    tier_col = {"EASY": "#4C9F70", "MEDIUM": "#E0A43A", "HARD": "#C8553D"}
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for r, s in enumerate(SIZE_LEVELS):
        for c, cl in enumerate(SCR_LEVELS):
            tier = score_to_tier(SIZE_POINTS[s] + SCR_POINTS[cl])
            ax.add_patch(plt.Rectangle((c, r), 1, 1, color=tier_col[tier], alpha=.85))
            ax.text(c + .5, r + .55, str(int(g_img.loc[s, cl])), ha="center",
                    va="center", fontsize=15, color="white", weight="bold")
            ax.text(c + .5, r + .25, tier, ha="center", va="center",
                    fontsize=8, color="white")
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_xticks([.5, 1.5, 2.5])
    ax.set_xticklabels([f"Low\n<{ce[0]:g}", f"Medium\n{ce[0]:g}-{ce[1]:g}",
                        f"High\n>={ce[1]:g}"])
    ax.set_yticks([.5, 1.5, 2.5])
    ax.set_yticklabels([f"Tiny\n<{se[0]:g} px", f"Small\n{se[0]:g}-{se[1]:g}",
                        f"Extended\n>={se[1]:g}"])
    ax.set_xlabel("SCR of hardest target")
    ax.set_ylabel("Area of hardest target")
    ax.set_title("Images per size x SCR cell")
    plt.tight_layout()
    plt.savefig(out / "grid_images.png", dpi=170)
    plt.close()

    def hist(v, name, edges=None, xlabel=None, log=False):
        v = pd.to_numeric(v, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if not len(v):
            return
        plt.figure(figsize=(6, 4))
        plt.hist(v, bins=50, color="#3B6E8F")
        for e in edges or []:
            plt.axvline(e, color="#C8553D", ls="--", lw=1.2)
        if log:
            plt.yscale("log")
        plt.xlabel(xlabel or name)
        plt.ylabel("count")
        plt.title(name)
        plt.tight_layout()
        plt.savefig(out / f"hist_{name}.png", dpi=150)
        plt.close()

    if len(T):
        hist(T["area"].clip(upper=T["area"].quantile(.99)), "area", se,
             "target area (px), clipped at p99")
        s = pd.to_numeric(T["scr"], errors="coerce")
        hist(s.clip(upper=s.quantile(.99)), "scr", ce, "SCR, clipped at p99")
    hist(I["n_targets"], "targets_per_image", None, "targets per image", log=True)

    print(f"Images: {len(I)}  (with targets: {n_pos}, negative: "
          f"{int((I['tier'] == 'NEGATIVE').sum())})   Targets: {len(T)}")
    print("\nTier summary:\n" + summary.to_string(index=False))
    print("\nSize x SCR grid (images, hardest target):\n" + g_img.to_string())
    print(f"\nOutputs in: {out.resolve()}")


if __name__ == "__main__":
    main()
