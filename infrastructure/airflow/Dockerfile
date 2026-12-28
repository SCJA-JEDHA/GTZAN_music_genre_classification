FROM apache/airflow:2.10.4-python3.11

USER root

RUN --mount=type=secret,id=musicai_ca_bundle,mode=0444 \
    ca_bundle=/etc/ssl/certs/ca-certificates.crt; \
    if [ -f /run/secrets/musicai_ca_bundle ]; then ca_bundle=/run/secrets/musicai_ca_bundle; fi; \
    sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources; \
    rm -f /etc/apt/sources.list.d/mariadb.list; \
    apt-get -o APT::Update::Error-Mode=any \
    -o Acquire::https::CaInfo="$ca_bundle" update \
    && apt-get -o Acquire::https::CaInfo="$ca_bundle" install -y --no-install-recommends \
    gosu \
    ffmpeg \
    libchromaprint-tools \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

USER airflow

COPY requirements.txt .
COPY constraints.txt .

RUN --mount=type=secret,id=musicai_ca_bundle,mode=0444 \
    if [ -f /run/secrets/musicai_ca_bundle ]; then export PIP_CERT=/run/secrets/musicai_ca_bundle; fi; \
    python -m pip install --no-cache-dir -c constraints.txt -r requirements.txt \
    && python -m pip check
