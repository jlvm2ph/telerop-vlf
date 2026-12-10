FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime
WORKDIR research
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY telerop telerop
COPY study study
ENTRYPOINT ["python", "-m", "telerop"]
