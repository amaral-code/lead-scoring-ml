"""Leads do gerador com o rótulo em 90 dias e o split no tempo do protocolo."""
from functools import lru_cache

import pandas as pd
from novatech.config import Config
from novatech.generate import generate

FIM = pd.Timestamp("2026-11-30")
MATURIDADE = pd.Timedelta(days=90)
CATEGORICAS = ["industry", "company_size", "seniority", "channel"]
NUMERICAS = ["page_views", "email_opens", "attended_webinar", "requested_demo"]
ENTRADAS = CATEGORICAS + NUMERICAS
TREINO_ATE = pd.Timestamp("2025-10-01")        # exclusivo
TESTE_DE = pd.Timestamp("2026-01-01")


@lru_cache(maxsize=1)
def leads() -> pd.DataFrame:
    d = generate(Config())["leads"]
    out = d[["lead_id", "created_date", "status", "converted_date", *ENTRADAS]].copy()
    maduro = out["created_date"] + MATURIDADE <= FIM
    converteu = (out["converted_date"] - out["created_date"]) <= MATURIDADE
    out["rotulo"] = converteu.astype(float).where(maduro)
    return out.sort_values(["created_date", "lead_id"], ignore_index=True)


def treino() -> pd.DataFrame:
    d = leads()
    return d[d["created_date"] < TREINO_ATE].dropna(subset=["rotulo"]).reset_index(drop=True)


def teste() -> pd.DataFrame:
    d = leads()
    return d[d["created_date"] >= TESTE_DE].dropna(subset=["rotulo"]).reset_index(drop=True)


def abertos() -> pd.DataFrame:
    """Os leads em aberto no CRM, que recebem o score."""
    d = leads()
    return d[d["status"].isin(["novo", "em_qualificacao"])].reset_index(drop=True)
