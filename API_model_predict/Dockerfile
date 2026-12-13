FROM python:3.11-slim

RUN apt-get update -y 
RUN apt-get install nano unzip curl -y


# Leverage layer caching: copy only reqs first
COPY requirements.txt requirements.txt
RUN pip install -r requirements.txt


COPY API_music_predict.py app.py

# Les variables (MLFLOW_TRACKING_URI, AWS_*...) viennent des secrets du Space HF
# ou de `docker run --env-file .env` en local : on ne copie jamais .env dans l'image.
# Port par défaut de HuggingFace (surchargé par PORT dans .env en local).
ENV PORT=7860
EXPOSE 7860
# # Copy all local files to /home/user/app with "user" as owner of these files
# # Always use --chown=user when using HUGGINGFACE to avoid permission errors
# COPY --chown=user . $HOME/app

CMD ["bash","-lc","fastapi run app.py --host 0.0.0.0 --port ${PORT}"]
