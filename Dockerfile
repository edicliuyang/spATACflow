# spATACflow 1.0: the conda environment of environment.yml with the package installed.
#
#   docker build -t spatacflow:1.0.0 .
#   docker run --rm -v /data:/data spatacflow:1.0.0 run --config /data/run.yaml
#
# Apptainer / Singularity on a cluster:
#   apptainer build spatacflow_1.0.0.sif docker-daemon://spatacflow:1.0.0
#   apptainer run --bind /data spatacflow_1.0.0.sif run --config /data/run.yaml
FROM mambaorg/micromamba:1.5.8

COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml && micromamba clean --all --yes

ARG MAMBA_DOCKERFILE_ACTIVATE=1
COPY --chown=$MAMBA_USER:$MAMBA_USER . /opt/spatacflow
RUN pip install --no-deps --no-cache-dir /opt/spatacflow && spatacflow --version

WORKDIR /work
ENTRYPOINT ["/usr/local/bin/_entrypoint.sh", "spatacflow"]
CMD ["--help"]
