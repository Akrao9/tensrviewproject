# The image every host of sdk/examples/multi_host_check.py runs: Python 3.11 and PyTorch 2.6 (the
# SDK's floors, CPU build), pyarrow 17 (the flight extra's floor), the SDK from this checkout, and a
# tensorquill-server built for Linux by the script (a release build without the S3 and GCS features).
# iproute2 gives tc netem; faketime gives libfaketime, which moves one host's wall clock.
FROM python:3.11-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends iproute2 faketime procps \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
       --extra-index-url https://pypi.org/simple torch==2.6.0 \
    && pip install --no-cache-dir pyarrow==17.0.0 numpy==1.26.4
COPY tensorquill-server /usr/local/bin/tensorquill-server
COPY sdk /opt/tensorquill/sdk
COPY server/Cargo.toml /opt/tensorquill/server/Cargo.toml
RUN TENSORQUILL_BUILD_SKIP_SERVER=1 pip install --no-cache-dir --no-deps /opt/tensorquill/sdk \
    && rm -rf /opt/tensorquill/sdk/build
COPY multi_host_check.py /opt/tensorquill/multi_host_check.py
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
WORKDIR /work
