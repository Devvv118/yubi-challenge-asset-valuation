FROM python:3.12.10-slim
WORKDIR /app
# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
# uv downloads in parallel and skips bytecode compilation, giving a smaller layer.
RUN pip install --no-cache-dir uv==0.5.11 \
    && uv pip install --system --no-cache -r requirements.txt \
    && pip uninstall -y uv
COPY . .
CMD ["python", "-m", "src.cli.evaluate_model", "--out", "outputs", "--ui"]
