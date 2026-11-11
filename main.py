
import os
import sys
import time
import uuid
import json
import logging
import joblib
import pandas as pd
import psutil

from datetime import datetime, timezone
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

# Configurar logs
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    stream=sys.stdout
)

logger = logging.getLogger("api_imoveis")

# Monitorar recursos do processo Python
processo = psutil.Process(os.getpid())

# Inicializar medição de CPU
processo.cpu_percent(interval=None)

# Registrar início da aplicação
inicio_aplicacao = time.time()

# Identificação da versão do modelo
MODEL_VERSION = "rf-imoveis-v1.0.0"

# Carregar modelo
diretorio = os.path.dirname(os.path.abspath(__file__))
caminho_modelo = os.path.join(diretorio, "modelo.joblib")

artefato = joblib.load(caminho_modelo)

modelo = artefato["modelo"]
colunas = artefato["colunas"]

# Identificar bairros conhecidos
bairros = (
    modelo.named_steps["preparacao"]
    .named_transformers_["categoricas"]
    .categories_[0]
)
bairros = sorted(bairros.tolist())

# Criar API
app = FastAPI(
    title="Previsão de Preços de Imóveis",
    description="API para estimar preços de apartamentos em São Paulo.",
    version="1.0.0"
)

# Registrar requisições
@app.middleware("http")
async def monitorar_requisicoes(request: Request, call_next):

    inicio = time.perf_counter()
    request_id = request.headers.get("Rndr-Id") or str(uuid.uuid4())
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code

        response.headers["X-Request-ID"] = request_id

        return response

    except Exception:
        logger.exception("Erro durante a requisição")
        raise

    finally:

      duracao = round(
          (time.perf_counter() - inicio) * 1000, 2
      )

      # Coletar recursos do processo
      memoria_mb = round(
          processo.memory_info().rss / (1024 * 1024), 2
      )

      cpu_percent = processo.cpu_percent(interval=None)

      registro = {
          "event": "http_request",
          "timestamp": datetime.now(timezone.utc).isoformat(),
          "request_id": request_id,
          "method": request.method,
          "path": request.url.path,
          "status_code": status_code,
          "latency_ms": duracao,
          "process_memory_mb": memoria_mb,
          "process_cpu_percent": cpu_percent,
          "model_version": MODEL_VERSION
      }

      logger.info(json.dumps(registro))

# Modelo de entrada
class ImovelEntrada(BaseModel):

    condo: float = Field(ge=0)
    size: float = Field(gt=0)

    rooms: int = Field(ge=0)
    toilets: int = Field(ge=0)
    suites: int = Field(ge=0)
    parking: int = Field(ge=0)

    elevator: int = Field(ge=0, le=1)
    furnished: int = Field(ge=0, le=1)
    swimming_pool: int = Field(ge=0, le=1)
    new: int = Field(ge=0, le=1)

    district: str = Field(min_length=1)

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)

# Página inicial
@app.get("/")
def inicio():

    return {
        "mensagem": "API de previsão de preços funcionando!",
        "versao_modelo": MODEL_VERSION
    }

# Verificação de disponibilidade
@app.get("/health")
def verificar():

    return {
        "status": "online",
        "model_loaded": modelo is not None,
        "model_version": MODEL_VERSION
    }

# Listar bairros conhecidos
@app.get("/bairros")
def listar_bairros():

    return {
        "quantidade": len(bairros),
        "bairros": bairros
    }

# Criar uma rota de monitoramento
@app.get("/metrics")
def metricas():

    return {
        "cpu_processo_percent": processo.cpu_percent(
            interval=None
        ),

        "memoria_processo_mb": round(
            processo.memory_info().rss / (1024 * 1024), 2
        ),

        "tempo_execucao_segundos": round(
            time.time() - inicio_aplicacao, 2
        ),

        "versao_modelo": MODEL_VERSION
    }

# Previsão de preços
@app.post("/prever")
def prever(dados: ImovelEntrada):

    registro = {
        "Condo": dados.condo,
        "Condo_Zero": int(dados.condo == 0),
        "Size": dados.size,
        "Rooms": dados.rooms,
        "Toilets": dados.toilets,
        "Suites": dados.suites,
        "Parking": dados.parking,
        "Elevator": dados.elevator,
        "Furnished": dados.furnished,
        "Swimming Pool": dados.swimming_pool,
        "New": dados.new,
        "District": dados.district,
        "Latitude": dados.latitude,
        "Longitude": dados.longitude
    }

    entrada = pd.DataFrame([registro], columns=colunas)

    preco = float(modelo.predict(entrada)[0])

    bairro_reconhecido = dados.district in bairros

    # Registrar evento da previsão sem armazenar os dados completos
    logger.info(json.dumps({
        "event": "prediction",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "bairro_reconhecido": bairro_reconhecido,
        "prediction_brl": round(preco, 2)
    }))

    return {
        "preco_estimado": round(preco, 2),
        "moeda": "BRL",
        "bairro_reconhecido": bairro_reconhecido,
        "aviso": None if bairro_reconhecido else
        "Bairro não identificado nos dados de treinamento.",
        "versao_modelo": MODEL_VERSION,
        "observacao": "Modelo baseado em anúncios de abril de 2019."
    }
