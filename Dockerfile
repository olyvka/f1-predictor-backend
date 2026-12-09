FROM python:3.11-slim

WORKDIR /code

# libgomp1 - системна залежність LightGBM (OpenMP) на Debian; без неї
# `import lightgbm` падає з OSError на завантаженні lib_lightgbm.so.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Налаштування для хостингу з малим обсягом пам'яті (Render Free - 512 МБ).
# DATA_UPDATE_HOURS=0: без фонового оновлення з Kaggle. Нові CSV змінюють
#   fingerprint датасету, і модель перенавчається прямо на сервері, а
#   тренування з нуля в 512 МБ не вміщується (процес вбиває OOM). Свіжі
#   дані потрапляють на сервер через коміт data/*.csv і новий деплой.
# FASTF1_CACHE_DIR: диск на free-плані ефемерний, кеш FastF1/OpenF1 у /tmp.
ENV DATA_UPDATE_HOURS=0 \
    FASTF1_CACHE_DIR=/tmp/fastf1-cache \
    PYTHONUNBUFFERED=1

COPY app ./app
# data/ потрібна ML-пайплайну (app/ml/) - з цих CSV будується датасет.
COPY data ./data

# Датасет і обидві моделі (після кваліфікації й до неї) тренуються під час
# збірки і лежать в образі (models/). На сервері вони лише завантажуються
# (~300 МБ пам'яті), а не тренуються. Fingerprint датасету - хеш вмісту
# CSV (app/ml/dataset.py), тож він збігається, доки data/ в образі та сама.
RUN python -c "from app.ml.dataset import get_dataset; \
from app.ml.train import get_model_bundle, get_pre_quali_bundle; \
d = get_dataset(); get_model_bundle(d); get_pre_quali_bundle(d)"

# Render/Railway підставляють свій $PORT - тому беремо його з середовища
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
