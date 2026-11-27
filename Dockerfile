FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt waitress
COPY . .
RUN test -f models/best_model.joblib || python main.py
EXPOSE 5000
CMD ["python", "run.py", "--demo", "--host", "0.0.0.0", "--port", "5000"]
