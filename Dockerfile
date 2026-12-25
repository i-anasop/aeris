# Runs the dashboard in demo mode (synthetic signal, no hardware).
FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir "numpy>=1.22" "pyserial>=3.5"
COPY host ./host
COPY dashboard ./dashboard
WORKDIR /app/host
EXPOSE 8000
CMD ["python", "live.py", "--demo", "--host", "0.0.0.0"]
