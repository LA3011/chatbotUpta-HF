FROM python:3.12-slim

# 1. Dependencias del sistema
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 2. Crear un usuario para HF (Seguridad)
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:${PATH}"

WORKDIR /home/user/app

# 3. Instalar dependencias
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 4. Copiar código
COPY --chown=user . .

# HF usa el puerto 7860 por defecto
EXPOSE 7860

# Importante: HF no permite múltiples workers en la capa gratuita (Free Tier)
# Es mejor dejarlo en 1 para evitar que maten el contenedor por exceso de RAM
CMD ["uvicorn", "rag_api:app", "--host", "0.0.0.0", "--port", "7860"]