"""SHAP dos dois modelos, somado por entrada, e os motivos de cada score em português."""
import numpy as np
import pandas as pd
import shap

from . import dados as D

NOME = {"requested_demo": "pedido de demo", "channel": "canal", "company_size": "porte", "seniority": "cargo",
        "industry": "setor", "page_views": "visitas ao site", "email_opens": "e-mails abertos",
        "attended_webinar": "webinar"}
CANAL = {"google_ads": "Google Ads", "linkedin_ads": "LinkedIn Ads", "email": "e-mail", "webinar": "webinar",
         "evento": "evento", "indicacao": "indicação", "organico": "orgânico"}


def _origem(coluna: str) -> str:
    resto = coluna.split("__", 1)[1]
    return next(e for e in sorted(D.ENTRADAS, key=len, reverse=True) if resto == e or resto.startswith(e + "_"))


def shap_por_entrada(pipe, d: pd.DataFrame, fundo: pd.DataFrame) -> pd.DataFrame:
    """Contribuição de cada entrada no log da chance. Uma categoria soma as colunas dela."""
    col, modelo = pipe.named_steps["colunas"], pipe.named_steps["modelo"]
    x = col.transform(d[D.ENTRADAS])
    if hasattr(modelo, "coef_"):
        # o padrão do shap amostra 100 linhas do fundo, e a soma deixa de fechar com o modelo
        b = col.transform(fundo[D.ENTRADAS])
        v = shap.LinearExplainer(modelo, shap.maskers.Independent(b, max_samples=len(b))).shap_values(x)
    else:
        v = shap.TreeExplainer(modelo).shap_values(x)
    nomes = [_origem(c) for c in col.get_feature_names_out()]
    return pd.DataFrame(v, columns=nomes, index=d.index).T.groupby(level=0).sum().T[D.ENTRADAS]


def importancia(v: pd.DataFrame) -> pd.Series:
    return v.abs().mean().rename(NOME).sort_values(ascending=False)


def _texto(e: str, linha: pd.Series) -> str:
    x = linha[e]
    if e == "requested_demo":
        return "pediu demo" if x else "não pediu demo"
    if e == "attended_webinar":
        return "participou de webinar" if x else "não participou de webinar"
    if e == "page_views":
        return f"{x} visitas ao site"
    if e == "email_opens":
        return f"{x} e-mails abertos"
    return f"{NOME[e]} {CANAL.get(x, x)}"


def motivos(v: pd.DataFrame, d: pd.DataFrame, n: int = 3) -> list[str]:
    """As n entradas que mais pesam em cada lead, com o sinal. É associação, não causa."""
    out = []
    for i in d.index:
        top = v.loc[i].abs().sort_values(ascending=False, kind="stable").index[:n]
        out.append("; ".join(f"{'+' if v.loc[i, e] > 0 else '-'} {_texto(e, d.loc[i])}" for e in top))
    return out


def conferir_soma(pipe, d: pd.DataFrame, fundo: pd.DataFrame) -> float:
    """Na logística, as contribuições mais a base têm de dar o log da chance do modelo."""
    col, modelo = pipe.named_steps["colunas"], pipe.named_steps["modelo"]
    base = modelo.decision_function(col.transform(fundo[D.ENTRADAS])).mean()
    soma = shap_por_entrada(pipe, d, fundo).sum(axis=1).to_numpy()
    return float(np.abs(base + soma - modelo.decision_function(col.transform(d[D.ENTRADAS]))).max())
