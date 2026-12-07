# Section registration app (LSFM → PS-OCT, then the 3D LSFM Zarr)

This folder is the hand-off for turning the registration into a BrainLife app. One command takes a section's PS-OCT
and LSFM slices (NRRD) and, optionally, the section's 3D LSFM Zarr. It registers the LSFM to the PS-OCT with the
method of the study, then applies the same transform to every plane of the Zarr, leaving the depth unchanged.

The deformable step can be done by three models, chosen with `--method`: **SynthMorph** (the default and the study's
chosen model: a pretrained network, one prediction; see [SynthMorph](#synthmorph)), **VoxelMorph** (trained on each
pair) or **anatomix** (a pretrained network, no training; see [anatomix](#anatomix)). Everything else (orientation, affine, cerebellum, outputs) is
the same for all three, so their results can be compared directly.

```bash
# SynthMorph (the default; needs its TensorFlow environment, see "SynthMorph environment" below; built into the Docker image)
python brainlife_app/register_section.py \
    --psoct Slice_077_Ref.nrrd --lsfm 077_488_small.nrrd \
    --zarr MN31_S077_251018_visor_488.zarr \
    --out output

# the same with VoxelMorph
python brainlife_app/register_section.py --method voxelmorph \
    --psoct Slice_077_Ref.nrrd --lsfm 077_488_small.nrrd \
    --zarr MN31_S077_251018_visor_488.zarr \
    --out output_voxelmorph

# the same with anatomix
python brainlife_app/register_section.py --method anatomix \
    --psoct Slice_077_Ref.nrrd --lsfm 077_488_small.nrrd \
    --zarr MN31_S077_251018_visor_488.zarr \
    --out output_anatomix

```

## What "the model" is

The three models live in separate folders under [model/](model/):

```
model/
├── voxelmorph/   VoxelMorph, and the steps all models share (orientation, affine, cerebellum)
├── anatomix/     the pretrained anatomix network and its settings
└── synthmorph/   the pretrained SynthMorph network and its settings
```

### VoxelMorph: [model/voxelmorph/](model/voxelmorph/)

Our VoxelMorph is **instance-specific**: a new network is trained on each section pair, at run time. It takes a
few minutes on a GPU. There is no single weights file that registers new sections. The model is the method with
all its settings fixed:

| File | Contents |
| --- | --- |
| `config.json` | Every setting: the "All steps" preprocessing, the affine and orientation search, cerebellum detection, the VoxelMorph architecture and its training hyperparameters (from the Bayesian optimization). |
| `cerebellum_template.npz` | The cerebellum outlined on slice 77's PS-OCT. It is carried to each new section so that the cerebellum, which the LSFM lacks, is left out of the fit. |
| `model_info.json` | Where the settings came from (base experiment, tuning run and its scores). |

The preprocessing, orientation, affine and cerebellum settings in this folder are used by anatomix and SynthMorph
too, so all three models start from the same affine and differ only in the deformable step.

### anatomix: [model/anatomix/](model/anatomix/)

| File | Contents |
| --- | --- |
| `anatomix.pth` | The pretrained anatomix weights (ICLR'25 release, 6M parameters, from the [anatomix repository](https://github.com/neel-dey/anatomix)). |
| `anatomix.json` | The anatomix settings (features, loss window, regularization, optimization schedule). |
| `LICENSE` | anatomix's MIT license, which covers the weights and the two files copied from it ([src/bcm_registration/anatomix/_network.py](../src/bcm_registration/anatomix/_network.py), [_mindssc.py](../src/bcm_registration/anatomix/_mindssc.py)). |

The anatomix code is in [src/bcm_registration/anatomix/](../src/bcm_registration/anatomix/), and the scripts that
score and tune it are in [scripts/anatomix/](../scripts/anatomix/).

### SynthMorph: [model/synthmorph/](model/synthmorph/)

SynthMorph (Hoffmann et al., IEEE TMI 2022) is a registration network trained only on random synthetic shapes, so it
does not depend on the contrast of the images. It registers a pair in a single prediction (a few seconds), with no
training or fitting on the pair.

| File | Contents |
| --- | --- |
| `synthmorph_demo_2d.h5` | The pretrained weights of the official 2D SynthMorph demo (VoxelMorph project, 33 MB). |
| `synthmorph.json` | The network and how it is run: the official demo's settings (input resized to 256 px on the long side, one pass, min-max intensity scaling). |
| `LICENSE` | The weights' Apache 2.0 license and the citation. |

The app runs the official demo settings because they were the most accurate on the held-out slice. The run settings
were also searched like the other models' (100 trials, Optuna, the same tuning slices; `scripts/synthmorph/`):

| Mean TRE (px) | Official demo settings | Best of the search (trial 33) |
| --- | --- | --- |
| Tuning slices (10) | 213.0 | 191.0 |
| Slice 77, held out (20 landmarks) | 115.0 (CI 83.8–147.4) | 137.3 (CI 100.6–175.5) |

The search improved the tuning slices but made slice 77 worse (+22.3 px, CI −2.1 to +47.8), and its best settings sat
at the edge of the searched range (smallest input size, most warp smoothing). So the demo settings were kept. For
comparison, the tuned VoxelMorph scored 240.7 and 120.1, and the tuned anatomix 216.8 and 122.4. With 20 landmarks
the three models are statistically tied on slice 77.

The code is in [src/bcm_registration/synthmorph/](../src/bcm_registration/synthmorph/). The network, weight loading
and resizing are Sophia's ([deep_registration/synthmorph/](../deep_registration/synthmorph/)), copied unchanged into
`worker.py` and checked to give the identical field.

#### SynthMorph environment

SynthMorph uses TensorFlow and the TensorFlow version of the `voxelmorph` package, while the app uses the PyTorch
`voxelmorph` 0.2. Both packages have the same name, so SynthMorph runs in its own Python environment (Python
3.10–3.12), started by the app as a separate process. The Docker image includes it. Elsewhere, create it once:

```bash
python3 -m venv .venv-synthmorph
.venv-synthmorph/bin/pip install -r brainlife_app/requirements-synthmorph.txt
.venv-synthmorph/bin/pip install --no-deps \
    https://github.com/adalca/neurite/archive/17aa080540b61e72ed1f5f37378df41c8278dc3e.zip \
    https://github.com/voxelmorph/voxelmorph/archive/cc84aa7fe255bac6f3bad6f124106e61ea9312cf.zip
```

The app finds it from `--synthmorph-python`, else `$SYNTHMORPH_PYTHON`, else `.venv-synthmorph/` at the repository
root. Without it, `--method synthmorph` stops at the start with a message saying so.

The network trained for a section is saved with its results (`registration/voxelmorph.pt`), along with the
transform it produced.

### Tuned settings

The VoxelMorph training hyperparameters come from Bayesian optimization (Optuna, Gaussian-process sampler). The search
ran 99 trials on slices 78, 79 and 96–103 and minimized the mean landmark error (TRE) after VoxelMorph. Slice 77 was
held out. Trial 93 was the best:

| Setting | Before tuning | Tuned |
| --- | --- | --- |
| learning rate | 1e-3 | 2.0e-4 |
| training iterations | 1500 | 3000 |
| NCC window | 9 | 7 |
| smoothness weight | 1.0 | 6.70 |
| mask overlap weight | 1.0 | 10.0 |
| folding penalty weight | 1.0 | 10.0 |
| integration steps | 7 | 9 |
| integration downsize | 2 | 2 |

Mean TRE in full-resolution LSFM pixels, with 95% bootstrap confidence intervals (100 resamples):

| | Before tuning | Tuned |
| --- | --- | --- |
| Tuning slices (10) | 406.0 | 240.7 (change −165, CI −466 to −6) |
| Tuning slices without slice 96 | 267.8 | 253.2 |
| Slice 77, held out (20 landmarks) | 127.1 (CI 80.7–171.8) | 120.1 (CI 78.1–160.5) |
| Change on slice 77 (paired by landmark) | | −7.0 (CI −13.8 to +1.1) |

Most of the gain on the tuning slices comes from slice 96. With the old settings, the registration failed there
(TRE 1649); with the tuned settings it does not (128). On the other slices the change is small. On slice 77 the tuned
settings are about 7 px better, but the confidence interval includes zero, so with 20 landmarks the improvement is
not statistically significant. No folding was introduced (0% folded pixels). The tuned settings were kept because they
are at least as accurate and avoid the slice 96 failure, which matters for an app that will see new sections.
Several values sit at the edge of the searched range: mask and folding weights at 10, 3000 iterations, and 9
integration steps. A wider search might find slightly better settings.

Results depend a little on the hardware, because GPU and CPU arithmetic differ slightly and training amplifies the
difference. Slice 77 with the tuned settings gave TRE 120.1 when trained on a V100 GPU (the numbers above) and 131.2
on a laptop CPU. That spread is about as large as the tuning gain on slice 77, so treat the tuned and old settings as
equally accurate on that slice.

To rebuild the model folder, for example after more tuning, run this in the main repository:

```bash
python brainlife_app/make_bundle.py --params results/tuning/summary.json
```

It needs slice 77's Slicer scene for the template.

## Inputs

| Option | Required | What |
| --- | --- | --- |
| `--method` | no | `synthmorph` (the default), `voxelmorph` or `anatomix`: which model does the deformable step. |
| `--psoct` | yes | PS-OCT slice: 2D NRRD, TIFF, JPEG or PNG. This is the fixed image; the outputs are in its frame. |
| `--lsfm` | yes | 2D LSFM slice of the same section: NRRD (e.g. the `*_488_small.nrrd` of the study's scenes), TIFF, JPEG or PNG. |
| `--psoct-spacing`, `--lsfm-spacing` | no | Pixel size given to an image input when it is converted to NRRD (default 1, as the study's NRRDs, which is what Slicer landmarks placed on them use). |
| `--zarr` | no | The section's 3D LSFM Zarr, either the light-sheet strip store (`visor_488_Pos0..N`) or a single 3D array. |
| `--psoct-landmarks`, `--lsfm-landmarks` | no | Matching Slicer landmark lists (`.mrk.json`), used only to report the landmark error (TRE). |
| `--slice` | no | Section number. By default it is read from the Zarr name (`_S077_`) or the LSFM file name. |
| `--lsfm-orientation` | no | `auto` (the default) searches 4 rotations, with and without mirroring. To force one, pass e.g. `180,1` (degrees counterclockwise, mirrored). |
| `--zarr-orientation` | no | How the Zarr planes are turned relative to the 2D LSFM: `auto`, or `transpose,flip_rows,flip_cols`. For the study's strip stores it is `0,1,0`. |
| `--zarr-level` | no | Pyramid level of the Zarr to read. 2 (the default) is a quarter of full size per side, which matches the 2D LSFM. |
| `--out-scale` | no | Output size relative to the full PS-OCT frame, for both the 2D image and the Zarr (default 0.5). |
| `--no-cerebellum` | no | Use for sections with no cerebellum. |
| `--zarr-unregistered` | no | Also write the Zarr only turned and resized, to compare with the registered one. |
| `--anatomix-model` | no | The anatomix folder (default `model/anatomix`). |
| `--anatomix-config` | no | Another anatomix settings file (default `anatomix.json` in that folder). |
| `--synthmorph-model` | no | The SynthMorph folder (default `model/synthmorph`). |
| `--synthmorph-config` | no | Another SynthMorph settings file (default `synthmorph.json` in that folder). |
| `--synthmorph-python` | no | Python of the SynthMorph environment (default `$SYNTHMORPH_PYTHON`, then `.venv-synthmorph/`). |
| `--device` | no | `auto` (GPU if available), `cpu`, `cuda`, or `cuda:N`. |

## Outputs (in `--out`)

| Path | What |
| --- | --- |
| `inputs/` | Only for TIFF/JPEG/PNG inputs: the NRRD each was converted to (the picture transposed into NRRD's axis order, one unit of space per pixel, as the study's NRRDs were made from its JPEGs). Both models use these. |
| `registered_lsfm.nrrd` | The LSFM resampled onto the PS-OCT grid (original intensities), with the PS-OCT's space and origin. |
| `<zarr name>_registered.zarr` | The 3D LSFM with the registration applied to every plane (depth unchanged). Planes are written with the frontal lobe on the left and the top of the brain up (the PS-OCT frame's two axes swapped, as 3D Slicer shows the PS-OCT); `apply_registration.py --layout psoct` keeps the PS-OCT frame's own axes instead. |
| `transforms/<slice>/` | The transform: `affine.npy`, `flow.npy` (VoxelMorph field), `meta.json`, and reference thumbnails. `zarr_3d_registration/apply_registration.py` reads this folder, so another Zarr of the same section can be registered later without retraining. |
| `registration/` | Checks: `fig_overlay.png` (PS-OCT and LSFM before, after the affine, after the deformable step), `fig_exclusion.png` (cerebellum), `metrics.json`, `fig_tre.png`/`tre.csv` with landmarks, and `voxelmorph.pt` (VoxelMorph) or `fig_anatomix_features.png` (anatomix: the network's features of both images, as colours). |
| `orientation_check.png`, `frame_check.png` | How the Zarr planes were matched to the 2D LSFM (only with `--zarr`). |
| `summary.json` | Method, inputs, orientation found, metrics (mask Dice, NMI, folding, TRE with landmarks), run time, settings. |

The registered Zarr can be viewed in Neuroglancer with `zarr_3d_registration/make_neuroglancer.py` (see that
folder's README).

### Metrics (`summary.json`, `registration/metrics.json`)

Each metric is reported at three stages: `Before` (LSFM only resized), `Affine` and `After` (the deformable step).

| Metric | What it measures | Better |
| --- | --- | --- |
| `tre_*` | Landmark error (TRE): distance between matching landmarks, full-resolution LSFM pixels. Only with landmarks. **The main measure.** | Lower |
| `nmi` | Normalized mutual information: how consistently the LSFM intensity predicts the PS-OCT intensity at the same place, inside the PS-OCT tissue with the cerebellum left out. Ranges from 1 (no relationship) to 2. It works across modalities with different contrasts, needs no landmarks, uses no tissue overlap, and none of the three methods optimizes it. Compare it between methods on the same section, not between sections. | Higher |
| `mask_dice` | Overlap of the two tissue masks. Optimistic: VoxelMorph and anatomix fit to it. | Higher |
| `correlation` | Pearson correlation of the two images. VoxelMorph trains on local correlation, so it favours VoxelMorph. | Higher |
| `folding_pct` | Share of the field where the warp folds over itself (`After` only). | 0 |

## Resources and run time

- A GPU is strongly recommended. With the tuned settings (3000 iterations), training took about 26 seconds per
  section on a V100 during the search. Add about a minute for the affine step and for writing the outputs. A CPU
  works, but takes around 10 minutes per section.
- SynthMorph is the fastest: the prediction takes a few seconds even on a CPU (slice 77: 0.9 min for the whole run on a
  laptop CPU, most of it the affine step and writing the outputs). The tuned anatomix fit is the slowest: about
  14 minutes per section on a laptop CPU.
- Memory: a few GB for the 2D registration. Writing a Zarr streams the planes in batches (`--z-batch`, default 4).
- The study's slice 77 Zarr (104 depth rows, output 6350 × 4100 per plane) took about 2 minutes on a V100 and is 1.5 GB compressed.

## Docker and BrainLife

Build from the repository root, because the app also uses `src/` and `zarr_3d_registration/`.
`Dockerfile.dockerignore` keeps the data out of the image.

```bash
docker build -f brainlife_app/Dockerfile -t bcm-section-registration .
docker run --gpus all -v /path/to/data:/data bcm-section-registration \
    --psoct /data/PSOCT.nrrd --lsfm /data/LSFM.nrrd --zarr /data/section.zarr --out /data/output
```

For BrainLife, [main](main) is the entry point (a Python script, like the rest of the app). It runs `register_section.py --brainlife-config config.json`,
which turns each key of BrainLife's `config.json` into the option of the same name (`psoct`, `lsfm`, `zarr`,
`zarr_level`, …), skipping empty values. [examples/config.example.json](examples/config.example.json) shows the keys. Results go to
`output/`.

## Tests

```bash
PYTHONPATH=src pytest brainlife_app/tests
```

The tests run on small synthetic slices and a small Zarr in a few seconds on a CPU. They check that every output is
written, that the registered LSFM lines up with the PS-OCT, and that each plane of the registered Zarr equals the 2D
result. The SynthMorph network itself is tested only when `SYNTHMORPH_PYTHON` points to its environment:

```bash
SYNTHMORPH_PYTHON=.venv-synthmorph/bin/python PYTHONPATH=src pytest brainlife_app/tests
```
