# The schemas come from medtech-telemetry-contract at the commit in contract-pin.json.
FROM python:3.11-slim-bookworm AS contract
WORKDIR /contract
COPY scripts/contract_schemas.py scripts/
COPY contracts/contract-pin.json contracts/
RUN python scripts/contract_schemas.py /schemas

FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libopenblas-dev \
    liblapack-dev \
    mosquitto-clients \
    --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
# setuptools and wheel only build packages, which the running service never does.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && pip uninstall -y setuptools wheel

# Copy source code
COPY src/ src/
COPY models/ models/
COPY --from=contract /schemas/ /usr/share/medtech/contracts/
COPY contracts/contract-pin.json /usr/share/medtech/contracts/

# Set environment variables
ENV PYTHONPATH=/app/src:$PYTHONPATH
ENV MQTT_BROKER=localhost
ENV MQTT_PORT=1883
ENV LOGLEVEL=INFO

# Run the application
HEALTHCHECK --interval=5s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os; os.kill(1, 0)" || exit 1

CMD ["python", "-m", "src"]