FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY finrisk ./finrisk
RUN pip install --no-cache-dir .
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/finrisk-mpl
ENTRYPOINT ["finrisk"]
CMD ["run", "--out", "/app/outputs"]
