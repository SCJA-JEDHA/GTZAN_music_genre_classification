FROM python:3.11

WORKDIR /home/app

COPY requirements.txt /dependencies/requirements.txt
RUN pip install --no-cache-dir -r /dependencies/requirements.txt

COPY write_auth_config.py /home/app/write_auth_config.py
ENV MLFLOW_AUTH_CONFIG_PATH=/tmp/basic_auth.ini
ENV MLFLOW_SERVER_CORS_ALLOWED_ORIGINS=https://cyrilbrg-mlflow-music.hf.space

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "python /home/app/write_auth_config.py \
    && mlflow db upgrade \"$BACKEND_STORE_URI\" \
    && python -m mlflow.server.auth db upgrade --url \"$BACKEND_STORE_URI\" \
    && exec mlflow server --app-name basic-auth -p \"$PORT\" --host 0.0.0.0 \
    --backend-store-uri \"${BACKEND_STORE_URI:?BACKEND_STORE_URI is required}\" \
    --default-artifact-root \"${ARTIFACT_ROOT:?ARTIFACT_ROOT is required}\" --allowed-hosts '*'"]