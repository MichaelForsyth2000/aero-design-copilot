# SU2, the open-source flow solver from Stanford. It has no Mac version on conda, so it runs in here.
FROM mambaorg/micromamba:2-debian13-slim
USER root
RUN micromamba install -y -n base -c conda-forge su2=8.5.0 && micromamba clean -ay
# MPI starts one copy of SU2 per core. These settings suit a container on one computer.
ENV PATH=/opt/conda/bin:$PATH HOME=/tmp OMP_NUM_THREADS=1 \
    OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
WORKDIR /work
