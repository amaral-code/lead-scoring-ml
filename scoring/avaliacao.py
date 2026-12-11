"""Abertura do teste, uma vez, com os modelos e parâmetros já gravados em docs/escolha.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from . import dados as D
from . import modelos as M

RAIZ = Path(__file__).resolve().parents[1]
ESCOLHA = json.loads((RAIZ / "docs/escolha.json").read_text(encoding="utf-8"))
REAMOSTRAS = 2000
QUENTE, MORNO = 0.20, 0.50   # os 20% de maior score; até 50%, morno


def final():
    return M.ajustar(ESCOLHA["escolhido"], ESCOLHA["params"], D.treino())


def xgb():
    return M.ajustar("XGBoost", ESCOLHA["params_xgboost"], D.treino())


def prob(modelo, d: pd.DataFrame) -> np.ndarray:
    return modelo.predict_proba(d[D.ENTRADAS])[:, 1]


def ainda_converte(idade: np.ndarray) -> np.ndarray:
    """Dos leads que convertem em 90 dias, a parte que ainda não tinha convertido aos `idade` dias (no treino)."""
    tr = D.treino()
    dias = np.sort((tr["converted_date"] - tr["created_date"]).dt.days[tr["rotulo"] == 1].to_numpy())
    return 1 - np.searchsorted(dias, np.asarray(idade), side="right") / len(dias)


def chance_hoje(p: np.ndarray, idade: np.ndarray) -> np.ndarray:
    """Chance de converter de um lead aberto há `idade` dias que ainda não converteu (Bayes sobre a chance na entrada).

    Quem converte converte cedo (mediana de 17 dias), então a chance cai rápido: aos 60 dias sobra 1,6% da de entrada.
    Em 6 fotos de 2026, a captura nos 20% de cima foi de 42,5% para 69,0% (experimentos/leads_parados.py).
    """
    s = ainda_converte(idade)
    return p * s / (1 - p + p * s)


def cortes(modelo) -> tuple[float, float]:
    """Cortes de Quente e Morno, fixados nos scores do treino."""
    p = prob(modelo, D.treino())
    return float(np.quantile(p, 1 - QUENTE)), float(np.quantile(p, 1 - MORNO))


def faixa(p: np.ndarray, quente: float, morno: float) -> np.ndarray:
    return np.select([p >= quente, p >= morno], ["Quente", "Morno"], "Frio")


def captura(y: np.ndarray, p: np.ndarray) -> float:
    """Parte das conversões que está nos 20% de maior score."""
    n = round(len(y) * QUENTE)
    return float(y[np.argsort(-p, kind="stable")[:n]].sum() / y.sum())


METRICAS = {"AUC": roc_auc_score, "Precisão média": average_precision_score, "Brier": brier_score_loss,
            "Captura nos 20%": captura}


def metricas(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    rng = np.random.default_rng(M.SEMENTE)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(REAMOSTRAS)]
    linhas = []
    for nome, f in METRICAS.items():
        v = [f(y[i], p[i]) for i in idx]
        linhas.append({"métrica": nome, "valor": f(y, p), "ic_baixo": np.quantile(v, 0.025), "ic_alto": np.quantile(v, 0.975)})
    return pd.DataFrame(linhas).set_index("métrica")


def por_faixa(y: np.ndarray, p: np.ndarray, c: tuple[float, float]) -> pd.DataFrame:
    t = pd.DataFrame({"faixa": faixa(p, *c), "y": y, "p": p}).groupby("faixa").agg(
        leads=("y", "size"), convertem=("y", "sum"), taxa=("y", "mean"), prevista=("p", "mean"))
    return t.reindex(["Quente", "Morno", "Frio"])
