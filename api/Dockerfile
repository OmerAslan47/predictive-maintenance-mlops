# 1. Temel imaj: Python 3.11 yüklü, küçültülmüş bir Linux
FROM python:3.11-slim

# 2. Konteyner içindeki çalışma klasörü
WORKDIR /app

# 3. Önce SADECE paket listesini kopyala ve paketleri kur
COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Sonra uygulama kodunu kopyala
COPY api/ ./api/

# 5. Python çıktısını ara belleğe almadan hemen yaz (loglar anında görünsün)
ENV PYTHONUNBUFFERED=1

# 6. Konteynerin dinleyeceği port (belgeleme amaçlı)
EXPOSE 8000

# 7. Konteyner başlayınca çalışacak komut
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
