import os
import csv
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _config_to_flat_kv(cfg) -> dict:
    out = {}
    for k in dir(cfg):
        if k.startswith("_"):
            continue
        try:
            v = getattr(cfg, k)
        except Exception:
            continue
        if callable(v):
            continue
        out[k] = v
    return out


def save_config_csv(path, *, args, cfg):
    rows = []
    for k, v in sorted(vars(args).items()):
        rows.append(("args", str(k), str(v)))
    for k, v in sorted(_config_to_flat_kv(cfg).items()):
        rows.append(("config", str(k), str(v)))

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "key", "value"])
        w.writerows(rows)


def merge_transition_counts_by_mn(dst, src):
    """
    In-place merge (sum) of transition counts.
    dst[(m,n)][i][j] += src[(m,n)][i][j]
    """
    for (m, n), by_i in src.items():
        dst_by_i = dst.get((m, n))
        if dst_by_i is None:
            dst_by_i = {}
            dst[(m, n)] = dst_by_i
        for i, by_j in by_i.items():
            dst_by_j = dst_by_i.get(i)
            if dst_by_j is None:
                dst_by_j = {}
                dst_by_i[i] = dst_by_j
            for j, c in by_j.items():
                dst_by_j[j] = dst_by_j.get(j, 0) + int(c)


def aggregate_transition_counts_by_m(transition_counts_by_mn):
    """
    Aggregate over target modes n to make one map per source mode m:
      C_m(i,j) = sum_{n != m} c_{m->n}(i,j)
    """
    out = {}
    for (m, n), by_i in transition_counts_by_mn.items():
        if m == n:
            continue
        dst_by_i = out.get(int(m))
        if dst_by_i is None:
            dst_by_i = {}
            out[int(m)] = dst_by_i
        for i, by_j in by_i.items():
            dst_by_j = dst_by_i.get(int(i))
            if dst_by_j is None:
                dst_by_j = {}
                dst_by_i[int(i)] = dst_by_j
            for j, c in by_j.items():
                dst_by_j[int(j)] = dst_by_j.get(int(j), 0) + int(c)
    return out


def stringify_transition_counts_by_mn(d):
    """
    Convert {(m,n): {i:{j:c}}} to JSON-friendly { "(m,n)": { "i": { "j": c } } }.
    """
    out = {}
    for (m, n), by_i in d.items():
        mn_key = f"({int(m)},{int(n)})"
        out_i = out.get(mn_key)
        if out_i is None:
            out_i = {}
            out[mn_key] = out_i
        for i, by_j in by_i.items():
            si = str(int(i))
            out_j = out_i.get(si)
            if out_j is None:
                out_j = {}
                out_i[si] = out_j
            for j, c in by_j.items():
                out_j[str(int(j))] = int(c)
    return out


def stringify_transition_counts_by_m(d):
    """
    Convert {m: {i:{j:c}}} to JSON-friendly { "m": { "i": { "j": c } } }.
    """
    out = {}
    for m, by_i in d.items():
        sm = str(int(m))
        out_i = out.get(sm)
        if out_i is None:
            out_i = {}
            out[sm] = out_i
        for i, by_j in by_i.items():
            si = str(int(i))
            out_j = out_i.get(si)
            if out_j is None:
                out_j = {}
                out_i[si] = out_j
            for j, c in by_j.items():
                out_j[str(int(j))] = int(c)
    return out


def save_depth_alignment_maps(transition_counts_by_m, *, depth: int, out_dir: str, step_idx: int, log1p: bool = True):
    """
    Save one PNG per epoch containing one map per source mode m (as subplots).
    Target modes n are assumed aggregated already.
    """
    os.makedirs(out_dir, exist_ok=True)
    depth = int(depth)
    modes = sorted(int(m) for m in transition_counts_by_m.keys())
    if len(modes) == 0:
        return

    mats = []
    vmax = 0.0
    for m in modes:
        by_i = transition_counts_by_m.get(m, {})
        mat = np.zeros((depth, depth), dtype=np.float32)  # rows=i, cols=j
        for i, by_j in by_i.items():
            i = int(i)
            if not (1 <= i <= depth):
                continue
            for j, c in by_j.items():
                j = int(j)
                if not (1 <= j <= depth):
                    continue
                mat[i - 1, j - 1] += float(c)
        view = np.log1p(mat) if log1p else mat
        mats.append((m, view))
        vmax = max(vmax, float(view.max(initial=0.0)))

    n = len(mats)
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 3.0 * rows), squeeze=False)

    label = "log1p(count)" if log1p else "count"
    img = None
    for idx, (m, view) in enumerate(mats):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c]
        img = ax.imshow(view, origin="lower", interpolation="nearest", vmin=0.0, vmax=max(vmax, 1e-8))
        try:
            ax.set_box_aspect(1)
        except Exception:
            ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"src m={int(m)}")
        if r == rows - 1:
            ax.set_xlabel("target depth j")
        if c == 0:
            ax.set_ylabel("source depth i")

    # hide unused axes
    for idx in range(n, rows * cols):
        r = idx // cols
        c = idx % cols
        axes[r][c].axis("off")

    fig.suptitle(f"Depth Alignment Maps (counts) step={int(step_idx)}", y=0.995)
    fig.tight_layout(rect=(0.0, 0.0, 0.95, 0.98))
    if img is not None:
        cax = fig.add_axes([0.955, 0.12, 0.015, 0.78])
        fig.colorbar(img, cax=cax, label=label)
    out_path = os.path.join(out_dir, f"depth_alignment_step{int(step_idx):06d}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

