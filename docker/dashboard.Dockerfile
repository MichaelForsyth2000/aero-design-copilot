# The dashboard: the page people see, and the Python server that predicts drag behind it.

# First build the page. Only the finished files are kept, not Node itself.
FROM node:24-slim AS page
WORKDIR /page
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci
COPY dashboard/ ./
RUN npm run build

# conda-forge has every package for both Intel and Apple/ARM computers. PyPI does not have gmsh for ARM.
FROM mambaorg/micromamba:2-debian13-slim
USER root
RUN micromamba install -y -n base -c conda-forge \
        python=3.13 "pytorch=2.15.*=cpu_generic*" vtk-base=9.7 python-gmsh=4.15 scikit-learn=1.10 pandas scipy \
        matplotlib-base fastapi uvicorn "anthropic>=2" httpx huggingface_hub \
    && micromamba clean -ay && rm -rf /opt/conda/pkgs /opt/conda/include
ENV PATH=/opt/conda/bin:$PATH PYTHONDONTWRITEBYTECODE=1 HOME=/tmp MPLCONFIGDIR=/tmp HF_HOME=/tmp/huggingface

WORKDIR /app
# The simulated cars' sizes, drag and lift, always the same version (AhmedML, CC BY-SA 4.0)
RUN python -c "from huggingface_hub import hf_hub_download as get; \
[get('neashton/ahmedml', name, repo_type='dataset', revision='02688c727cdb8dc8678e28abc6bbbb7e93c5fa15', \
     local_dir='data/raw/ahmedml') for name in ('force_mom_all.csv', 'geo_parameters_all.csv')]"
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN PYTHONPATH= python -m pip install --no-deps --no-cache-dir --no-build-isolation -e .
COPY scripts/ scripts/
COPY results/ results/
COPY models/network_full.pt models/
COPY --from=page /page/dist dashboard/dist

# An ordinary user, who may only write where a downloaded airflow slice is kept
RUN useradd --uid 1000 aero && chmod -R a+rX /app && mkdir -p data/processed/airflow \
    && chown aero data/processed/airflow
USER aero
EXPOSE 8001
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8001/api/health', timeout=4)"]
CMD ["uvicorn", "--factory", "aero_copilot.api:make_app", "--host", "0.0.0.0", "--port", "8001"]
