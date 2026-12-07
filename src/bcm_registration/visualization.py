"""Figures and interactive overlays.

Per-slice figures are written by ``pipeline.register_slice``. ``load_display_images`` and ``warp_for_display``
rebuild a registered slice from its saved affine and field (no retraining); ``show_overlay_grid`` draws PS-OCT/LSFM
overlays for any number of slices and experiments with one opacity setting, and ``save_overlay_grid_html`` writes the
same grid as a stand-alone web page with a live opacity slider.
"""
import base64
import io
import json
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import zoom

from .affine import affine_warp
from .data_io import extract_scene, read_image
from .evaluation import STAGES, warp_field
from .masks import tissue_mask
from .preprocessing import normalize_tissue

# (PS-OCT color, LSFM color) as RGB; each pair adds up to white, so well-aligned tissue looks gray
COLOR_PAIRS = {
    "Green / Magenta": ((0, 1, 0), (1, 0, 1)),
    "Cyan / Red": ((0, 1, 1), (1, 0, 0)),
    "Blue / Yellow": ((0, 0.4, 1), (1, 0.8, 0)),
}


# ---------------------------------------------------------------- per-slice figures

def plot_exclusion(pair, path):
    """Save the tissue masks and the excluded cerebellum on the PS-OCT.

    Parameters
    ----------
    pair : dict
        From ``registration.prepare_pair``.
    path : str or pathlib.Path
        PNG file to write.
    """
    fig, ax = plt.subplots(1, 2, figsize=(10, 7))
    ax[0].imshow(pair["fixed_w"], cmap="gray")
    ax[0].contour(pair["fixed_m"], [0.5], colors="lime")
    ax[0].contour(pair["moving_m_a"], [0.5], colors="magenta")
    ax[0].contour(pair["exclude"], [0.5], colors="cyan")
    ax[0].set_title("PS-OCT tissue (green), LSFM tissue after affine\n(magenta), excluded cerebellum (cyan)")
    ax[1].imshow(pair["fixed_w"], cmap="gray")
    ax[1].imshow(np.ma.masked_where(~pair["exclude"], pair["exclude"]), cmap="cool", alpha=0.4)
    ax[1].set_title(f"Excluded cerebellum: {pair['exclude'].mean():.1%} of the image")
    for a in ax:
        a.axis("off")
    _save(fig, path)


def plot_stage_overlays(pair, details, path):
    """Save PS-OCT (green) / LSFM (magenta) overlays before, after the affine and after VoxelMorph.

    Parameters
    ----------
    pair : dict
    details : dict
        From ``evaluation.evaluate_pair``.
    path : str or pathlib.Path
    """
    landmarks = details["landmarks"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 8))
    for a, s in zip(ax, STAGES):
        moving = details["images"][s]
        a.imshow(np.clip(np.stack([moving, pair["fixed_w"], moving], -1), 0, 1))
        tre = f"\nmean TRE {landmarks['errors'][s].mean():.0f} px" if landmarks else ""
        a.set_title(f"{s}: PS-OCT (green) + LSFM (magenta){tre}")
        a.axis("off")
    _save(fig, path)


def plot_landmarks(slice_data, details, path):
    """Save the LSFM landmarks (green) and where the PS-OCT landmarks land at each stage, joined by lines.

    Parameters
    ----------
    slice_data : SliceData
    details : dict
        From ``evaluation.evaluate_pair`` (needs landmarks).
    path : str or pathlib.Path
    """
    lm = details["landmarks"]
    step = max(1, int(max(slice_data.moving.shape) // 1000))
    moving = slice_data.moving[::step, ::step]
    q = lm["moving_points"] / step
    fig, ax = plt.subplots(1, 3, figsize=(18, 9))
    for a, s, color in zip(ax, STAGES, ["red", "orange", "magenta"]):
        m = lm["mapped"][s] / step
        a.imshow(np.log1p(moving), cmap="gray")
        for qi, mi in zip(q, m):
            a.plot([qi[1], mi[1]], [qi[0], mi[0]], color="yellow", lw=0.8)
        a.scatter(q[:, 1], q[:, 0], c="lime", s=15)
        a.scatter(m[:, 1], m[:, 0], c=color, marker="x", s=25)
        for k, qi in zip(lm["labels"], q):
            a.text(qi[1] + 5, qi[0] - 5, k, color="yellow", fontsize=7)
        a.set_title(f"{s}: mean TRE {lm['errors'][s].mean():.0f} px")
        a.axis("off")
    _save(fig, path)


def plot_segmentations(pair, details, rows, path):
    """Save the PS-OCT (green) and LSFM (magenta) segmentation outlines at each stage.

    Parameters
    ----------
    pair, details : dict
    rows : list of dict
        Metrics rows (for the Dice in the titles).
    path : str or pathlib.Path
    """
    by_stage = {r["stage"]: r for r in rows}
    fig, ax = plt.subplots(1, 3, figsize=(15, 8))
    for a, s in zip(ax, STAGES):
        a.imshow(pair["fixed_w"], cmap="gray")
        a.contour(details["fixed_segmentation"], [0.5], colors="lime")
        a.contour(details["segmentations"][s], [0.5], colors="magenta")
        a.set_title(f"{s}: segmentation Dice {by_stage[s]['seg_dice']:.3f}")
        a.axis("off")
    _save(fig, path)


def plot_tre_by_slice(rows, path):
    """Save a bar chart of mean TRE per slice and stage.

    Parameters
    ----------
    rows : list of dict
        Metrics rows of an experiment.
    path : str or pathlib.Path
    """
    slices = sorted({r["slice"] for r in rows})
    x = np.arange(len(slices))
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(slices)), 4))
    for i, (stage, color) in enumerate(zip(STAGES, ["tab:red", "tab:orange", "tab:purple"])):
        values = [next((r.get("tre_mean", np.nan) for r in rows if r["slice"] == s and r["stage"] == stage), np.nan)
                  for s in slices]
        ax.bar(x + (i - 1) * 0.27, values, 0.27, label=stage, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(slices)
    ax.set_xlabel("slice")
    ax.set_ylabel("mean TRE (LSFM pixels)")
    ax.legend()
    ax.set_title("Landmark TRE by slice")
    _save(fig, path)


# (key, title, lower is better, number format) for plot_metric_matrix
MATRIX_METRICS = (("tre_mean", "Mean TRE (LSFM px)", True, "{:.0f}"),
                  ("seg_dice", "Segmentation Dice", False, "{:.3f}"),
                  ("hd95_seg", "HD95 (PS-OCT px)", True, "{:.0f}"),
                  ("hd95_seg_without_excluded", "HD95 without cerebellum", True, "{:.0f}"))


def plot_metric_matrix(table, path, metrics=MATRIX_METRICS, heading="After VoxelMorph"):
    """Save heatmaps of slices (rows) x experiments (columns), one per metric, with the values written in.

    Each row is shaded on its own, from worst (light) to best (dark) experiment for that slice, so the colors compare
    experiments rather than slices. Dice and HD95 scored against an automated
    segmentation are marked with ``*``, since they are not comparable with scores against manual segmentations.

    Parameters
    ----------
    table : list of dict
        From ``pipeline.per_slice_table``.
    path : str or pathlib.Path
        PNG file to write.
    metrics : sequence of tuple
        ``(key, title, lower_is_better, format)`` per heatmap.
    heading : str
        Figure title.
    """
    slices = sorted({r["slice"] for r in table})
    experiments = list(dict.fromkeys(r["experiment"] for r in table))
    cell = {(r["slice"], r["experiment"]): r for r in table}
    ncols = min(2, len(metrics))
    nrows = -(-len(metrics) // ncols)
    size = (2.2 * len(experiments) * ncols + 1, (1.6 + 0.6 * len(slices)) * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False)
    for ax in axes.ravel()[len(metrics):]:
        ax.axis("off")
    for ax, (key, title, lower_better, fmt) in zip(axes.ravel(), metrics):
        values = np.array([[cell.get((s, e), {}).get(key, np.nan) for e in experiments] for s in slices], float)
        score = -values if lower_better else values
        lo, hi = np.nanmin(score, axis=1, keepdims=True), np.nanmax(score, axis=1, keepdims=True)
        with np.errstate(invalid="ignore"):
            shade = np.where(hi > lo, (score - lo) / (hi - lo), 0.5)   # 0 = worst, 1 = best in its row
        ax.imshow(0.15 + 0.7 * shade, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i, s in enumerate(slices):
            for j, e in enumerate(experiments):
                auto = key != "tre_mean" and cell.get((s, e), {}).get("seg_source") == "automated"
                text = "-" if np.isnan(values[i, j]) else fmt.format(values[i, j]) + ("*" if auto else "")
                ax.text(j, i, text, ha="center", va="center", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
        ax.set_xticks(range(len(experiments)))
        ax.set_xticklabels(experiments, rotation=20, ha="right", fontsize=9)
        ax.set_yticks(range(len(slices)))
        ax.set_yticklabels([f"Slice {s}" for s in slices])
        ax.set_title(f"{title}, {'lower' if lower_better else 'higher'} is better", fontsize=10)
    fig.suptitle(f"{heading}: darker = better within each slice  (* scored against an automated segmentation)",
                 fontsize=11)
    _save(fig, path)


def _save(fig, path):
    """Lay out, save (150 dpi) and close a figure."""
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- overlays rebuilt from saved results

def load_display_images(scene_path, work_shape, panel_max=500):
    """Read a slice's images once and prepare them for display.

    Every experiment is shown with the same images (PS-OCT, and the log-scaled LSFM, normalized inside the tissue),
    so only the deformation differs between experiments.

    Parameters
    ----------
    scene_path : str
        The slice's scene (.mrb).
    work_shape : tuple
        Working resolution of the saved results (the shape of ``flow.npy`` without its first axis).
    panel_max : int
        Longest side of the displayed images.

    Returns
    -------
    dict
        ``fixed`` (PS-OCT in [0, 1]), ``moving`` (normalized LSFM on the PS-OCT frame), ``moving_mask``,
        ``work_shape`` and ``display_shape``; pass it to ``warp_for_display``.
    """
    with tempfile.TemporaryDirectory() as tmp:
        files = extract_scene(scene_path, tmp)
        fixed, _ = read_image(files["fixed"])
        moving, _ = read_image(files["moving"])
    ds = tuple(int(round(s * min(1.0, panel_max / max(fixed.shape)))) for s in fixed.shape)
    # tissue masks at the working resolution (as in the registration), resampled to the display size
    fixed_m, moving_m = (zoom(tissue_mask(zoom(a, np.divide(work_shape, a.shape), order=1)).astype(np.float32),
                              np.divide(ds, work_shape), order=1) > 0.5 for a in (fixed, moving))
    fixed_d, moving_d = (zoom(a, np.divide(ds, a.shape), order=1) for a in (fixed, moving))
    return {"fixed": _stretch(normalize_tissue(fixed_d, fixed_m), fixed_m),
            "moving": normalize_tissue(np.log1p(np.maximum(moving_d, 0)), moving_m),
            "moving_mask": moving_m, "work_shape": tuple(work_shape), "display_shape": ds}


def warp_for_display(display, run_dir):
    """The LSFM at each stage of one registration, rebuilt from its saved ``affine.npy`` and ``flow.npy``.

    Parameters
    ----------
    display : dict
        From ``load_display_images``.
    run_dir : str or pathlib.Path
        The slice's results folder (``results/<experiment>/<slice>/``).

    Returns
    -------
    dict
        LSFM in [0, 1] per stage (``"Before"``, ``"Affine"``, ``"After"``), on the PS-OCT grid.
    """
    theta = np.load(os.path.join(run_dir, "affine.npy"))
    flow = np.load(os.path.join(run_dir, "flow.npy"))
    ds, ws = display["display_shape"], display["work_shape"]
    scale = (np.array(ds, float) - 1) / (np.array(ws, float) - 1)
    flow_d = np.stack([zoom(flow[d], np.divide(ds, flow[d].shape), order=1) * scale[d] for d in range(2)])
    flow_d = flow_d.astype(np.float32)
    affine = affine_warp(display["moving"], theta)
    after = warp_field(affine, flow_d)
    return {"Before": _stretch(display["moving"], display["moving_mask"]), "Affine": _stretch(affine, affine > 0),
            "After": _stretch(after, after > 0)}


def _stretch(image, mask):
    """Display contrast: tissue spans the full 0-1 range."""
    lo, hi = np.percentile(image[mask], [2, 98])
    return np.clip((image - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


def overlay(fixed, moving, opacity, colors="Green / Magenta"):
    """Color overlay of two images.

    Parameters
    ----------
    fixed, moving : numpy.ndarray
        Images in [0, 1] on the same grid.
    opacity : float
        LSFM opacity: 0 shows only the PS-OCT, 0.5 both at full brightness, 1 only the LSFM.
    colors : str
        Key of ``COLOR_PAIRS``.

    Returns
    -------
    numpy.ndarray
        RGB image in [0, 1].
    """
    c_fix, c_mov = (np.array(c, np.float32) for c in COLOR_PAIRS[colors])
    w_fix = min(1.0, 2 * (1 - opacity))
    w_mov = min(1.0, 2 * opacity)
    return np.clip(w_fix * fixed[..., None] * c_fix + w_mov * moving[..., None] * c_mov, 0, 1)


def build_overlay_grid(experiments, slices, scenes, results_root, panel_max=400, rows=None):
    """Collect display images and metrics for a grid of slices (rows) x experiments (columns).

    Parameters
    ----------
    experiments : dict
        ``{column title: experiment name}`` (results folder ``results_root/<name>``).
    slices : list of str
        Slice ids (rows).
    scenes : dict
        ``{slice id: scene path}``.
    results_root : str or pathlib.Path
    panel_max : int
        Longest side of each panel.
    rows : list of tuple or None
        Instead of ``slices``: ``(row label, slice id, {column title: experiment name})`` per row, so rows can show
        the same slice from different experiments (e.g. ``config.TEAR_ROWS``). The column titles come from
        ``experiments``.

    Returns
    -------
    dict
        ``experiments``, ``slices`` (the row labels), and per row: ``fixed`` image, ``moving[title][stage]`` images and
        ``metrics[title][stage]`` rows. Experiments without results for a slice are left out of that row.
    """
    if rows is None:
        rows = [(s, s, experiments) for s in slices]
    grid = {"experiments": dict(experiments), "slices": [label for label, _, _ in rows], "fixed": {}, "moving": {},
            "metrics": {}}
    for s, slice_id, row_experiments in rows:
        runs = {title: os.path.join(str(results_root), name, slice_id) for title, name in row_experiments.items()
                if os.path.exists(os.path.join(str(results_root), name, slice_id, "flow.npy"))}
        display = None
        for title, run_dir in runs.items():
            if display is None:   # read the slice once, for all experiments
                work_shape = np.load(os.path.join(run_dir, "flow.npy"), mmap_mode="r").shape[1:]
                display = load_display_images(scenes[slice_id], work_shape, panel_max)
                grid["fixed"][s] = display["fixed"]
            grid["moving"].setdefault(s, {})[title] = warp_for_display(display, run_dir)
            metrics_path = os.path.join(run_dir, "metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path) as f:
                    grid["metrics"].setdefault(s, {})[title] = {r["stage"]: r for r in json.load(f)}
        print(f"Slice {s}: {len(grid['moving'].get(s, {}))} of {len(experiments)} experiments")
    return grid


def panel_title(grid, slice_id, title, stage):
    """Caption of one overlay panel: slice, mean TRE, segmentation Dice and HD95.

    Parameters
    ----------
    grid : dict
        From ``build_overlay_grid``; its ``metrics`` hold the metrics per slice, row title and stage.
    slice_id : str
        Section number, e.g. ``"097"``.
    title : str
        Row (experiment) title.
    stage : str
        ``"Before"``, ``"Affine"`` or ``"After"``.

    Returns
    -------
    str
        For example ``"Slice 097 | TRE 210 px | seg Dice 0.870 | HD95 1215 px"``; the Dice is labelled "auto seg
        Dice" when scored on automated masks, a missing value shows as "-", and HD95 is left out when not available.
    """
    m = grid["metrics"].get(slice_id, {}).get(title, {}).get(stage, {})
    tre = f"TRE {m['tre_mean']:.0f} px" if m.get("tre_mean") is not None else "TRE -"
    label = "auto seg Dice" if m.get("seg_source") == "automated" else "seg Dice"
    seg = f"{label} {m['seg_dice']:.3f}" if m.get("seg_dice") is not None else f"{label} -"
    hd95 = m.get("hd95_seg")
    hd95 = f" | HD95 {hd95:.0f} px" if hd95 is not None and np.isfinite(hd95) else ""   # older results have none
    return f"Slice {slice_id} | {tre} | {seg}{hd95}"


def show_overlay_grid(grid, opacity=0.5, stage="After", colors="Green / Magenta"):
    """Draw the grid; every panel uses the same LSFM opacity, stage and colors.

    Parameters
    ----------
    grid : dict
        From ``build_overlay_grid``.
    opacity : float
        LSFM opacity (0 to 1).
    stage : str
        ``"Before"``, ``"Affine"`` or ``"After"``.
    colors : str
        Key of ``COLOR_PAIRS``.
    """
    titles, slices = list(grid["experiments"]), grid["slices"]
    fig, axes = plt.subplots(len(slices), len(titles), figsize=(3.4 * len(titles), 4.6 * len(slices)), squeeze=False)
    for i, s in enumerate(slices):
        for j, title in enumerate(titles):
            ax = axes[i, j]
            ax.axis("off")
            moving = grid["moving"].get(s, {}).get(title)
            if moving is None:
                ax.text(0.5, 0.5, f"Slice {s}\nnot run yet", ha="center", va="center", transform=ax.transAxes)
                continue
            ax.imshow(overlay(grid["fixed"][s], moving[stage], opacity, colors))
            ax.set_title(panel_title(grid, s, title, stage).replace(" | ", "\n", 1), fontsize=8)
    for j, title in enumerate(titles):
        axes[0, j].annotate(title, (0.5, 1.16), xycoords="axes fraction", ha="center", fontsize=11, weight="bold")
    c_fix, c_mov = colors.split(" / ")
    fig.suptitle(f"PS-OCT ({c_fix.lower()}) + LSFM {stage.lower()} ({c_mov.lower()}), LSFM opacity {opacity:.2f}",
                 fontsize=14, y=1.0)
    fig.tight_layout()
    plt.show()


def interactive_overlay_grid(grid):
    """Jupyter controls for the grid: an LSFM opacity slider, stage buttons and a color menu that redraw every panel.

    Parameters
    ----------
    grid : dict
        From ``build_overlay_grid``.

    Returns
    -------
    ipywidgets.interactive
        Display it (last line of a notebook cell) to show the controls and the grid.
    """
    import ipywidgets as widgets

    return widgets.interactive(
        show_overlay_grid,
        grid=widgets.fixed(grid),
        opacity=widgets.FloatSlider(value=0.5, min=0, max=1, step=0.05, description="LSFM opacity",
                                    continuous_update=False, style={"description_width": "initial"}),
        stage=widgets.ToggleButtons(options=list(STAGES), value="After", description=" "),
        colors=widgets.Dropdown(options=list(COLOR_PAIRS), description="Colors"))


def save_overlay_grid_html(grid, path, heading="Registration overlays"):
    """Write the grid as a stand-alone web page with a live opacity slider, stage choice and colors.

    Parameters
    ----------
    grid : dict
        From ``build_overlay_grid``.
    path : str or pathlib.Path
        HTML file to write.
    heading : str
        Page title.

    Returns
    -------
    str
        The path written.
    """
    data = {"slices": grid["slices"], "variants": list(grid["experiments"]), "stages": list(STAGES),
            "colors": {k: [list(v[0]), list(v[1])] for k, v in COLOR_PAIRS.items()},
            "fixed": {s: _png64(img) for s, img in grid["fixed"].items()},
            "moving": {s: {t: {st: _png64(img) for st, img in stages.items()} for t, stages in row.items()}
                       for s, row in grid["moving"].items()},
            "titles": {s: {t: {st: panel_title(grid, s, t, st) for st in STAGES} for t in row}
                       for s, row in grid["moving"].items()}}
    html = _GRID_HTML.replace("__HEADING__", heading).replace("__DATA__", json.dumps(data))
    with open(path, "w") as f:
        f.write(html)
    return str(path)


def _png64(image):
    """Image in [0, 1] -> PNG data URL (for embedding in HTML)."""
    buf = io.BytesIO()
    Image.fromarray((image * 255).astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_GRID_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>__HEADING__</title>
<style>
body{font-family:sans-serif;margin:16px;background:#fff;color:#111}
.ctl{display:flex;flex-wrap:wrap;gap:16px;align-items:center;margin-bottom:12px;position:sticky;top:0;background:#fff;padding:8px 0;z-index:1}
.grid{display:grid;gap:10px}
.cell{text-align:center;font-size:12px}
.head{font-weight:bold;font-size:15px;text-align:center}
canvas{width:100%;height:auto;background:#000}
@media (max-width:700px){.grid{grid-template-columns:1fr !important}.head{display:none}}
</style></head><body>
<h2>__HEADING__</h2>
<div class="ctl">
 <label>LSFM opacity <input id="op" type="range" min="0" max="1" step="0.01" value="0.5"> <span id="opv">0.50</span></label>
 <span id="stages"></span>
 <label>Colors <select id="col"></select></label>
</div>
<div class="grid" id="grid"></div>
<script>
const D = __DATA__;
const grid = document.getElementById("grid");
grid.style.gridTemplateColumns = `repeat(${D.variants.length}, 1fr)`;
for (const v of D.variants) { const h = document.createElement("div"); h.className = "head"; h.textContent = v; grid.appendChild(h); }
const st = document.getElementById("stages");
D.stages.forEach(s => { st.insertAdjacentHTML("beforeend", `<label><input type="radio" name="stage" value="${s}"${s === "After" ? " checked" : ""}> ${s}</label> `); });
const sel = document.getElementById("col");
for (const k in D.colors) sel.add(new Option(k, k));
const px = {}, panels = [];
function load(key, src) { return new Promise(r => { const im = new Image(); im.onload = () => { const c = document.createElement("canvas");
  c.width = im.width; c.height = im.height; const x = c.getContext("2d"); x.drawImage(im, 0, 0);
  px[key] = x.getImageData(0, 0, im.width, im.height); r(); }; im.src = src; }); }
const jobs = [];
for (const s of D.slices) for (const v of D.variants) {
  const cell = document.createElement("div"); cell.className = "cell"; grid.appendChild(cell);
  if (!D.moving[s] || !D.moving[s][v]) { cell.innerHTML = `<p>Slice ${s}<br>not run yet</p>`; continue; }
  const title = document.createElement("div"), cv = document.createElement("canvas");
  cell.appendChild(title); cell.appendChild(cv); panels.push({s, v, title, cv});
  jobs.push(load(`f${s}`, D.fixed[s]));
  for (const g of D.stages) jobs.push(load(`m${s}|${v}|${g}`, D.moving[s][v][g]));
}
function draw() {
  const op = +document.getElementById("op").value, g = document.querySelector("input[name=stage]:checked").value;
  const [cf, cm] = D.colors[sel.value], wf = Math.min(1, 2 * (1 - op)), wm = Math.min(1, 2 * op);
  document.getElementById("opv").textContent = op.toFixed(2);
  for (const p of panels) {
    const f = px[`f${p.s}`], m = px[`m${p.s}|${p.v}|${g}`];
    p.cv.width = f.width; p.cv.height = f.height;
    const ctx = p.cv.getContext("2d"), out = ctx.createImageData(f.width, f.height), o = out.data, a = f.data, b = m.data;
    for (let i = 0; i < o.length; i += 4) { const x = wf * a[i], y = wm * b[i];
      for (let j = 0; j < 3; j++) o[i + j] = Math.min(255, x * cf[j] + y * cm[j]); o[i + 3] = 255; }
    ctx.putImageData(out, 0, 0);
    p.title.textContent = D.titles[p.s][p.v][g];
  }
}
document.querySelectorAll("input,select").forEach(e => e.addEventListener("input", draw));
Promise.all(jobs).then(draw);
</script></body></html>"""
