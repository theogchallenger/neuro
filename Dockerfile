FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY brain_memory ./brain_memory
COPY neuro_sensory_demo.py ./

RUN pip install --no-cache-dir -r requirements.txt

ENV NEURO_HOST=0.0.0.0
ENV PORT=8765
EXPOSE 8765

CMD ["python3", "neuro_sensory_demo.py"]
