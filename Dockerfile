FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
ENV PORT=5000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY churn_model.py .
COPY train_model.py .
COPY model.pkl .
COPY templates ./templates
COPY static ./static
COPY WA_Fn-UseC_-Telco-Customer-Churn.csv .

EXPOSE 5000

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} app:app"]
