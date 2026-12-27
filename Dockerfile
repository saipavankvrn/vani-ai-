FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUTF8=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY static static
RUN useradd --create-home vaani
USER vaani
# Hosts such as Render provide PORT.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
