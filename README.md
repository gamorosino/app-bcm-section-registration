# BCM section registration: BrainLife app hand-off

Registers one brain section's 2D LSFM slice to its PS-OCT slice and, optionally, applies the same transform to every
depth plane of the section's 3D LSFM Zarr. The deformable model is **SynthMorph** by default (pretrained, no training
at run time); VoxelMorph and anatomix are available with `--method`.

The full documentation (every option, input and output, the BrainLife `config.json` keys, the three models, run times
and memory) is in [brainlife_app/README.md](brainlife_app/README.md).

## What is in this folder

```
brainlife_app/              the app
    register_section.py       the command-line program (all options: --help)
    main                      BrainLife entry point: reads ./config.json, writes ./output
    examples/config.example.json   the BrainLife config.json keys, with example values
    Dockerfile                builds the image (run from this folder, see below)
    requirements.txt          packages of the app (PyTorch comes with the Docker base image)
    requirements-synthmorph.txt    packages of SynthMorph's separate TensorFlow environment
    model/synthmorph/         SynthMorph weights and settings (the default model)
    model/voxelmorph/         settings of the shared steps and of VoxelMorph, cerebellum template
    model/anatomix/           anatomix weights and settings
    tests/                    pytest suite on synthetic images (no data needed)
src/bcm_registration/       the registration code the app imports
zarr_3d_registration/       applies the 2D result to the 3D Zarr (zreg/ and apply_registration.py)
configs/pre_all.json        used only by the tests
```

Keep this layout: the Dockerfile and the app expect these folders side by side.

## Build and run with Docker (recommended)

```bash
docker build -f brainlife_app/Dockerfile -t bcm-section-registration .
docker run --gpus all -v $PWD/data:/data bcm-section-registration \
    --psoct /data/PSOCT.nrrd --lsfm /data/LSFM.nrrd --zarr /data/section.zarr --out /data/output
```

The image contains both Python environments (PyTorch for the app, TensorFlow for SynthMorph) and sets
`SYNTHMORPH_PYTHON`, so no extra option is needed. On BrainLife, run `brainlife_app/main` inside the container; it
reads the inputs from `./config.json` (keys as in `examples/config.example.json`) and writes the results to `./output`.

## Run without Docker

```bash
pip install -r brainlife_app/requirements.txt          # after installing PyTorch for your machine
export PYTHONPATH=$PWD/src:$PWD/zarr_3d_registration
python brainlife_app/register_section.py --psoct PSOCT.nrrd --lsfm LSFM.nrrd --out output
```

SynthMorph also needs its own TensorFlow environment (instructions in brainlife_app/README.md, "SynthMorph
environment"); give its python with `--synthmorph-python` or `SYNTHMORPH_PYTHON`. Without it, use
`--method voxelmorph` or `--method anatomix`.

## Tests

```bash
PYTHONPATH=src:zarr_3d_registration python -m pytest brainlife_app/tests
```

21 tests pass on a laptop; the test of the real SynthMorph network is skipped unless `SYNTHMORPH_PYTHON` is set.

## Notes

- The Docker image has not been built by the team yet (Docker was not available on our machines); the same packages
  install and run outside Docker. Please tell us if the build needs changes.
- Inputs can be NRRD, TIFF, JPEG or PNG; landmarks (3D Slicer `.mrk.json`) are optional and only used to report the
  landmark error.
- Each run writes the registered LSFM (`registered_lsfm.nrrd`), the reusable transform (`transforms/`), check figures,
  and `summary.json` with the metrics (TRE with landmarks, NMI, mask Dice, folding).
