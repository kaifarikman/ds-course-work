FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY sources.yaml ./sources.yaml

ENV COLLECTOR_CONFIG=/app/sources.yaml \
    COLLECTOR_DATA_DIR=/data
VOLUME /data

# docker run --rm -v "$PWD/data/sms:/data" sms-collector run
# docker run --rm -v "$PWD/data/sms:/data" sms-collector build-pool   # без сети, по сохранённому raw/
ENTRYPOINT ["sms-collector"]
CMD ["run"]
