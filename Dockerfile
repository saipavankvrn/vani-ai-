FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONUTF8=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY static static
# /srv must be writable for the SQLite fallback when DATABASE_URL is unset or unreachable.
RUN useradd --create-home vaani && chown vaani /srv
USER vaani
# Hosts such as Render provide PORT.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
