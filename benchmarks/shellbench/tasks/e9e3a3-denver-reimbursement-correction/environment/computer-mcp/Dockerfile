FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    chromium \
    fluxbox \
    iptables \
    netbase \
    scrot \
    x11-utils \
    x11vnc \
    xdotool \
    xvfb \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir fastmcp==2.11.3 pillow==10.4.0

WORKDIR /app
COPY server.py /app/server.py
EXPOSE 8000 5900
CMD ["python", "/app/server.py"]
