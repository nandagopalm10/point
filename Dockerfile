# API + worker image (CUDA runtime so the same image can run the GPU worker)
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends python3.11 python3.11-venv python3-pip \
        libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python3.11 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app
COPY requirements-scan2bim.txt .
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124 && \
    pip install --no-cache-dir torch-scatter -f https://data.pyg.org/whl/torch-2.5.1+cu124.html && \
    pip install --no-cache-dir -r requirements-scan2bim.txt
COPY scan2bim ./scan2bim
COPY aux_functions.py generate_ifc.py space_generator.py interior_reconstruction.py plotting_functions.py ./
EXPOSE 8800
CMD ["uvicorn", "scan2bim.api.app:app", "--host", "0.0.0.0", "--port", "8800"]
