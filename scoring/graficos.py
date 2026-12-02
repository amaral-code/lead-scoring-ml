"""Gráficos do README. Verde aumenta a chance, vermelho diminui."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from . import avaliacao as A
from . import dados as D
from . import explicacao as E

AZUL, CINZA, VERDE, VERMELHO = "#2A6FDB", "#9AA5B1", "#2E8B57", "#C8372D"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
PCT = mtick.FuncFormatter(lambda v, _: f"{v * 100:.0f}%")


def _salvar(fig, caminho: Path):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(caminho, dpi=150, bbox_inches="tight")
    plt.close(fig)


def importancia(caminho: Path):
    tr = D.treino()
    a = E.importancia(E.shap_por_entrada(A.final(), tr, tr))
    b = E.importancia(E.shap_por_entrada(A.xgb(), tr, tr)).reindex(a.index)
    y = np.arange(len(a))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(y - 0.2, a, 0.38, color=AZUL, label="logística (escolhida)")
    ax.barh(y + 0.2, b, 0.38, color=CINZA, label="XGBoost")
    ax.set_yticks(y, a.index)
    ax.invert_yaxis()
    ax.set_xlabel("peso médio no score (|SHAP|, log da chance)")
    ax.legend(frameon=False)
    ax.set_title("O que mais pesa no score, nos dois modelos", loc="left", fontweight="bold")
    _salvar(fig, caminho)


def faixas(caminho: Path):
    m, t = A.final(), D.teste()
    f = A.por_faixa(t["rotulo"].to_numpy(), A.prob(m, t), A.cortes(m))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(f))
    ax.bar(x - 0.2, f["prevista"], 0.38, color=CINZA, label="chance prevista")
    ax.bar(x + 0.2, f["taxa"], 0.38, color=AZUL, label="converteram de fato")
    for i, (p, q) in enumerate(zip(f["prevista"], f["taxa"])):
        for dx, v in ((-0.2, p), (0.2, q)):
            ax.text(i + dx, v, f"{v * 100:.1f}%".replace(".", ","), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [f"{n} ({int(k)} leads)" for n, k in zip(f.index, f["leads"])])
    ax.yaxis.set_major_formatter(PCT)
    ax.legend(frameon=False)
    ax.set_title("Teste de 2026: previsto e real por faixa", loc="left", fontweight="bold")
    _salvar(fig, caminho)


def ganho(caminho: Path):
    m, t = A.final(), D.teste()
    y, p = t["rotulo"].to_numpy(), A.prob(m, t)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(1, len(y) + 1) / len(y)
    ax.plot(x, np.cumsum(y[np.argsort(-p, kind="stable")]) / y.sum(), color=AZUL, lw=2.2, label="ligar pela ordem do score")
    ax.plot([0, 1], [0, 1], color=CINZA, ls="--", label="ordem qualquer")
    c = A.captura(y, p)
    ax.plot([A.QUENTE], [c], "o", color=AZUL)
    ax.annotate(f"20% dos leads: {c * 100:.0f}% das conversões", (A.QUENTE, c), xytext=(12, -14), textcoords="offset points")
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("leads procurados")
    ax.set_ylabel("conversões alcançadas")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Teste de 2026: quanto a ordem do score adianta", loc="left", fontweight="bold")
    _salvar(fig, caminho)


def um_lead(caminho: Path):
    d = D.abertos()
    m = A.final()
    p = pd.Series(A.prob(m, d), index=d.index)
    i = p.idxmax()
    v = E.shap_por_entrada(m, d.loc[[i]], D.treino()).loc[i]
    v = v.reindex(v.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh([E._texto(e, d.loc[i]) for e in v.index], v, color=[VERDE if x > 0 else VERMELHO for x in v])
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("contribuição no score (SHAP, log da chance)")
    ax.set_title(f"Por que o lead {d.loc[i, 'lead_id']} tem score {round(p[i] * 100)}", loc="left", fontweight="bold")
    _salvar(fig, caminho)


def todos(pasta: Path):
    for n, f in (("1-importancia.png", importancia), ("2-faixas.png", faixas), ("3-ganho.png", ganho), ("4-um-lead.png", um_lead)):
        f(pasta / n)
