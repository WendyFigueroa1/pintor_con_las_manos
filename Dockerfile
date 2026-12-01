FROM python:3.12-slim

# Librerías del sistema que necesita MediaPipe (libGLESv2 es la que faltaba)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgles2 libegl1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .

# Render entrega el puerto en la variable PORT; app.py ya la lee
CMD ["python", "app.py"]
