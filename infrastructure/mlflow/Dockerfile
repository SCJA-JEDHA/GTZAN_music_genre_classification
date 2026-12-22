FROM python:3.11

WORKDIR /home/app

COPY requirements.txt /dependencies/requirements.txt
RUN pip install --no-cache-dir -r /dependencies/requirements.txt

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "exec mlflow server -p \"$PORT\" --host 0.0.0.0 --backend-store-uri \"${BACKEND_STORE_URI:?BACKEND_STORE_URI is required}\" --default-artifact-root \"${ARTIFACT_ROOT:?ARTIFACT_ROOT is required}\" --allowed-hosts '*'"]