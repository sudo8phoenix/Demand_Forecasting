FROM node:20-slim

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY package*.json ./
RUN npm install

# Install torch separately with its own index
RUN pip3 install --break-system-packages \
    torch --index-url https://download.pytorch.org/whl/cpu

# Install everything else from PyPI
RUN pip3 install --break-system-packages \
    chronos-forecasting \
    gluonts \
    pandas \
    numpy \
    matplotlib \
    lightning \
    transformers \
    lightgbm \
    xgboost \
    scikit-learn \
    joblib \
    pyarrow

COPY . .
EXPOSE 5557
CMD ["node", "server.js"]
