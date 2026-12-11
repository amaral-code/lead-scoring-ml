"""O score de um lead em aberto há semanas ainda vale?

O score é a chance de converter em 90 dias, calculada na entrada. Mas quem converte converte cedo (mediana de 17
dias no treino); um lead aberto há 60 dias que ainda não converteu tem bem menos chance do que tinha na entrada.
Para medir, tira fotos da base no fim de cada mês de 2026 (fora do treino): em cada foto, os leads em aberto (entraram
nos últimos 90 dias e não converteram até ali) e se converteram depois dela. Compara:
- na entrada: o score como é gravado no CRM;
- hoje: o mesmo score corrigido pela idade, P(converte | ainda não converteu aos `idade` dias), com a demora até
  converter medida no treino.

    python experimentos/leads_parados.py      # grava resultados/leads_parados.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from scoring import avaliacao as A  # noqa: E402
from scoring import dados as D  # noqa: E402

FOTOS = pd.date_range("2026-03-31", "2026-08-31", freq="ME")   # a última ainda tem 90 dias de futuro até FIM


def ainda_converte(idade: np.ndarray) -> np.ndarray:
    """Dos que convertem em 90 dias, a parte que ainda não converteu aos `idade` dias (treino)."""
    tr = D.treino()
    dias = (tr["converted_date"] - tr["created_date"]).dt.days[tr["rotulo"] == 1].to_numpy()
    return np.array([(dias > a).mean() for a in idade])


def chance_hoje(p: np.ndarray, idade: np.ndarray) -> np.ndarray:
    s = ainda_converte(idade)
    return p * s / (1 - p + p * s)


def fotos(modelo) -> pd.DataFrame:
    L, partes = D.leads(), []
    for s in FOTOS:
        o = L[(L["created_date"] <= s) & (L["created_date"] > s - D.MATURIDADE) & ~(L["converted_date"] <= s)].copy()
        o["foto"], o["idade"] = s, (s - o["created_date"]).dt.days
        o["y"] = ((o["converted_date"] > s) & (o["converted_date"] - o["created_date"] <= D.MATURIDADE)).astype(int)
        o["na_entrada"] = A.prob(modelo, o)
        o["hoje"] = chance_hoje(o["na_entrada"].to_numpy(), o["idade"].to_numpy())
        partes.append(o)
    return pd.concat(partes, ignore_index=True)


def comparar(o: pd.DataFrame) -> pd.DataFrame:
    linhas = []
    for c in ("na_entrada", "hoje"):
        top = o.groupby("foto", group_keys=False).apply(lambda g, c=c: g.nlargest(round(len(g) * A.QUENTE), c))
        linhas.append({"score": c, "auc": round(roc_auc_score(o["y"], o[c]), 3),
                       "captura_nos_20": round(top["y"].sum() / o["y"].sum(), 3),
                       "prevista_nos_20": round(top[c].mean(), 3), "real_nos_20": round(top["y"].mean(), 3),
                       "prevista_media": round(o[c].mean(), 3), "real_media": round(o["y"].mean(), 3),
                       "idade_media_nos_20": round(top["idade"].mean(), 1)})
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    o = fotos(A.final())
    r = comparar(o)
    print(f"{len(FOTOS)} fotos, {len(o)} leads em aberto, {o['y'].sum()} converteram depois")
    print(r.to_string(index=False))
    (RAIZ / "resultados").mkdir(exist_ok=True)
    r.to_csv(RAIZ / "resultados" / "leads_parados.csv", index=False, lineterminator="\n")
