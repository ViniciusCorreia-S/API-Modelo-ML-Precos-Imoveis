
import os
import joblib
import pandas as pd

# Importações da API
from fastapi import FastAPI
from pydantic import BaseModel, Field

# Localizar e carregar o modelo
diretorio = os.path.dirname(os.path.abspath(__file__))
caminho_modelo = os.path.join(diretorio, "modelo.joblib")

artefato = joblib.load(caminho_modelo)

modelo = artefato["modelo"]
colunas = artefato["colunas"]

# Criar API
app = FastAPI(
    title="Previsão de Preços de Imóveis",
    description="API para estimar preços de apartamentos em São Paulo.",
    version="1.0.0"
)

# Definir informações recebidas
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


@app.get("/")
def inicio():
    return {
        "mensagem": "API de previsão de preços funcionando!"
    }


@app.get("/health")
def verificar():
    return {"status": "online"}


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

    preco = modelo.predict(entrada)[0]

    bairros = (
        modelo.named_steps["preparacao"]
        .named_transformers_["categoricas"]
        .categories_[0]
    )

    bairro_reconhecido = dados.district in bairros

    return {
        "preco_estimado": round(float(preco), 2),
        "moeda": "BRL",
        "bairro_reconhecido": bool(bairro_reconhecido),
        "aviso": None if bairro_reconhecido else
        "Bairro não identificado nos dados de treinamento."
    }
