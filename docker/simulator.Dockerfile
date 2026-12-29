# SU2 with a small server in front, so that simulations can run on a computer of their own.
FROM mambaorg/micromamba:2-debian13-slim
USER root
RUN micromamba install -y -n base -c conda-forge su2=8.5.0 python fastapi uvicorn && micromamba clean -ay
# MPI starts one copy of SU2 per core. These settings suit a container on one computer.
ENV PATH=/opt/conda/bin:$PATH HOME=/tmp OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app AERO_JOBS=/simulations \
    PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe

WORKDIR /app
# Only the three files it needs. The rest of the project stays out of this machine.
COPY src/aero_copilot/__init__.py src/aero_copilot/login.py src/aero_copilot/simulator.py aero_copilot/
RUN useradd --uid 1000 aero && chmod -R a+rX /app && mkdir /simulations && chown aero /simulations
USER aero
EXPOSE 8002
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8002/api/health', timeout=4)"]
CMD ["uvicorn", "--factory", "aero_copilot.simulator:make_app", "--host", "0.0.0.0", "--port", "8002"]
