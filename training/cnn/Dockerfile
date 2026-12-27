FROM python:3.12-slim
WORKDIR /app

COPY requirements_cnn.txt .
COPY cnn_model.py .
COPY train_cnn.py .
COPY image_dataset.py .

RUN pip install --no-cache-dir -r requirements_cnn.txt

CMD ["python", "-u","train_cnn.py"]
