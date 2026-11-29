FROM python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    PYSAD_DATA_DIR=/tmp/pysad-data \
    PORT=7860

COPY requirements.txt ./
COPY wheels ./wheels
RUN pip install --no-cache-dir -r requirements.txt ./wheels/pysad-*.whl

COPY server.py app.py engine.py live.html ./
COPY data ./data

RUN chown -R user:user /home/user/app
USER user

EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
