FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files and train SVM models inside the container
COPY . .
RUN python train_model.py && python image_classifier.py

# Hugging Face Spaces uses port 7860 by default; Render/other hosts override PORT
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT:-7860} --workers 2 --timeout 120"]
