# Container for the section registration app. Build from the repository root (the app uses src/ and
# zarr_3d_registration/ as well as this folder):
#
#   docker build -f brainlife_app/Dockerfile -t bcm-section-registration .
#   docker run --gpus all -v $PWD/data:/data bcm-section-registration \
#       --psoct /data/PSOCT.nrrd --lsfm /data/LSFM.nrrd --zarr /data/section.zarr --out /data/output
#
# brainlife_app/Dockerfile.dockerignore keeps the data and results out of the build.
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app
COPY brainlife_app/requirements.txt /app/brainlife_app/requirements.txt
RUN pip install --no-cache-dir -r /app/brainlife_app/requirements.txt

# SynthMorph (--method synthmorph) runs in its own TensorFlow environment (it needs the TensorFlow voxelmorph; the app
# uses the PyTorch voxelmorph 0.2). register_section.py finds it through SYNTHMORPH_PYTHON.
COPY brainlife_app/requirements-synthmorph.txt /app/brainlife_app/requirements-synthmorph.txt
RUN python -m venv /opt/synthmorph \
 && /opt/synthmorph/bin/pip install --no-cache-dir -r /app/brainlife_app/requirements-synthmorph.txt \
 && /opt/synthmorph/bin/pip install --no-cache-dir --no-deps \
      https://github.com/adalca/neurite/archive/17aa080540b61e72ed1f5f37378df41c8278dc3e.zip \
      https://github.com/voxelmorph/voxelmorph/archive/cc84aa7fe255bac6f3bad6f124106e61ea9312cf.zip

COPY src /app/src
COPY zarr_3d_registration/zreg /app/zarr_3d_registration/zreg
COPY zarr_3d_registration/apply_registration.py /app/zarr_3d_registration/apply_registration.py
COPY brainlife_app /app/brainlife_app

ENV PYTHONPATH=/app/src:/app/zarr_3d_registration \
    MPLBACKEND=Agg \
    SYNTHMORPH_PYTHON=/opt/synthmorph/bin/python
ENTRYPOINT ["python", "/app/brainlife_app/register_section.py"]
