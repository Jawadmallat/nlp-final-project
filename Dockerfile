FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PIP_RETRIES=10 PIP_DEFAULT_TIMEOUT=100

# The CPU build of PyTorch keeps the image much smaller than the default CUDA build.
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The demo runs without root rights, so its user must be able to read every file.
RUN useradd --create-home demo
USER demo
COPY --chown=demo .streamlit .streamlit
COPY --chown=demo configs configs
COPY --chown=demo models models
COPY --chown=demo results/similarity.json results/similarity.json
COPY --chown=demo src src
COPY --chown=demo app.py .

EXPOSE 8501
HEALTHCHECK --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
