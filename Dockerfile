FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8050

HEALTHCHECK CMD python -c "import requests; requests.get('http://localhost:8050')" || exit 1

CMD ["python", "app_dash.py"]
