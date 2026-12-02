"""Candidatos, validação no tempo e a regra de escolha do protocolo. Nada aqui lê o teste."""
import math
from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .dados import CATEGORICAS, ENTRADAS, NUMERICAS

SEMENTE = 14
DOBRAS = 5
GRADE_LOGISTICA = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
GRADE_XGBOOST = [{"max_depth": p, "learning_rate": t, "n_estimators": n, "min_child_weight": m}
                 for p, t, n, m in product((2, 3, 4), (0.03, 0.1), (100, 300), (1, 10))]


def _colunas(escala: bool) -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS),
        ("num", StandardScaler() if escala else "passthrough", NUMERICAS)])


def logistica(**p) -> Pipeline:
    return Pipeline([("colunas", _colunas(True)), ("modelo", LogisticRegression(max_iter=2000, **p))])


def xgboost(**p) -> Pipeline:
    return Pipeline([("colunas", _colunas(False)), ("modelo", XGBClassifier(
        eval_metric="logloss", subsample=0.8, colsample_bytree=0.8, random_state=SEMENTE, n_jobs=1, **p))])


FABRICA = {"logística": (logistica, GRADE_LOGISTICA), "XGBoost": (xgboost, GRADE_XGBOOST)}


def auc_por_dobra(criar, params: dict, d: pd.DataFrame) -> np.ndarray:
    # d vem ordenado por data: cada dobra treina no passado e mede no trecho seguinte
    aucs = []
    for tr, va in TimeSeriesSplit(DOBRAS).split(d):
        m = criar(**params).fit(d.loc[tr, ENTRADAS], d.loc[tr, "rotulo"])
        aucs.append(roc_auc_score(d.loc[va, "rotulo"], m.predict_proba(d.loc[va, ENTRADAS])[:, 1]))
    return np.array(aucs)


def validar(d: pd.DataFrame) -> dict:
    """O melhor de cada família na validação e a decisão pela regra de 1 erro padrão."""
    melhor = {}
    for nome, (criar, grade) in FABRICA.items():
        resultados = [(p, auc_por_dobra(criar, p, d)) for p in grade]
        params, aucs = max(resultados, key=lambda r: r[1].mean())
        melhor[nome] = {"params": params, "aucs": aucs, "media": aucs.mean(), "tentativas": len(grade)}
    dif = melhor["XGBoost"]["aucs"] - melhor["logística"]["aucs"]
    erro = dif.std(ddof=1) / math.sqrt(DOBRAS)
    escolhido = "XGBoost" if dif.mean() > erro else "logística"
    return {"modelos": melhor, "diferenca": dif.mean(), "erro_padrao": erro, "escolhido": escolhido}


def ajustar(nome: str, params: dict, d: pd.DataFrame) -> Pipeline:
    return FABRICA[nome][0](**params).fit(d[ENTRADAS], d["rotulo"])
