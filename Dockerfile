FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ranker ./ranker
COPY config ./config
COPY data ./data
COPY outputs ./outputs
COPY app ./app
COPY pyproject.toml .

CMD ["python", "-m", "ranker.rank", "--candidates", "data/sample_candidates.json", "--out", "outputs/submission.csv"]
