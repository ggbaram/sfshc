FROM python:3.13-slim
WORKDIR /qhub-mvp-api
COPY ./qhub-mvp-api/requirements.txt /qhub-mvp-api/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /qhub-mvp-api/requirements.txt
COPY ./qhub-mvp-api /qhub-mvp-api

COPY ./qhub-mvp-api/start.sh /qhub-mvp-api/start.sh
RUN chmod +x /qhub-mvp-api/start.sh

CMD ["/qhub-mvp-api/start.sh"]
