"""python -m scoring relatorio              gráficos, docs/resultados.md e entregas/score_dos_leads.csv
python -m scoring validar                refaz a validação cruzada (só treino) e confere docs/escolha.json
python -m scoring carregar --org ALIAS   grava o score nos leads em aberto do Salesforce"""
import argparse

from . import avaliacao as A
from . import crm, graficos
from . import dados as D
from . import explicacao as E
from . import modelos as M

RAIZ = A.RAIZ


def br(v: float, casas: int = 3) -> str:
    return f"{v:.{casas}f}".replace(".", ",")


def pct(v: float) -> str:
    return br(v * 100, 1) + "%"


def resultados_md() -> str:
    tr, te = D.treino(), D.teste()
    m, x = A.final(), A.xgb()
    y = te["rotulo"].to_numpy()
    linhas = ["# Resultados", "", "Gerado por `python -m scoring relatorio`.", "",
              f"Treino: {len(tr)} leads, {pct(tr['rotulo'].mean())} convertem em 90 dias. "
              f"Teste: {len(te)} leads, {pct(y.mean())}.", "",
              "## Validação (só treino)", "",
              f"AUC média: logística {br(A.ESCOLHA['auc_logistica'], 4)}, XGBoost {br(A.ESCOLHA['auc_xgboost'], 4)}; diferença "
              f"{br(A.ESCOLHA['diferenca'], 4)}, erro padrão {br(A.ESCOLHA['erro_padrao'], 4)}. Escolhida: logística.", "",
              "## Teste (IC 95% por bootstrap)", "", "| Métrica | Logística (escolhida) | XGBoost |", "| --- | ---: | ---: |"]
    a, b = A.metricas(y, A.prob(m, te)), A.metricas(y, A.prob(x, te))
    for n in a.index:
        linhas.append("| " + n + " | " + " | ".join(f"{br(t.loc[n, 'valor'])} ({br(t.loc[n, 'ic_baixo'])} a {br(t.loc[n, 'ic_alto'])})"
                                                   for t in (a, b)) + " |")
    c = A.cortes(m)
    linhas += ["", "## Faixas no teste", "", f"Cortes fixados no treino: Quente a partir de {pct(c[0])}, Morno a partir de {pct(c[1])}.",
               "", "| Faixa | Leads | Convertem | Taxa | Prevista |", "| --- | ---: | ---: | ---: | ---: |"]
    linhas += [f"| {f} | {int(r.leads)} | {int(r.convertem)} | {pct(r.taxa)} | {pct(r.prevista)} |"
               for f, r in A.por_faixa(y, A.prob(m, te), c).iterrows()]
    linhas += ["", "## Peso de cada entrada (|SHAP| médio no treino)", "", "| Entrada | Logística | XGBoost |", "| --- | ---: | ---: |"]
    ia, ib = E.importancia(E.shap_por_entrada(m, tr, tr)), E.importancia(E.shap_por_entrada(x, tr, tr))
    linhas += [f"| {e} | {br(v)} | {br(ib[e])} |" for e, v in ia.items()]
    lista, ab = crm.lista(), D.abertos()
    f = lista["Faixa_do_Score__c"].value_counts()
    entrada = A.prob(m, ab).sum()
    linhas += ["", "## Leads em aberto com score", "",
               "O score é a chance de hoje: a chance da entrada corrigida pelos dias em aberto sem converter.", "",
               f"{f.sum()}: " + ", ".join(f"{n} {f[n]}" for n in ("Quente", "Morno", "Frio")) + ". "
               f"Conversões esperadas: {br(lista['Score_do_Lead__c'].sum() / 100, 0)} "
               f"(pela chance da entrada seriam {br(entrada, 0)})."]
    return "\n".join(linhas) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m scoring", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("comando", choices=["relatorio", "validar", "carregar"])
    p.add_argument("--org")
    a = p.parse_args(argv)
    if a.comando == "validar":
        r = M.validar(D.treino())
        assert r["escolhido"] == A.ESCOLHA["escolhido"] and r["modelos"][r["escolhido"]]["params"] == A.ESCOLHA["params"]
        print({n: br(v["media"], 4) for n, v in r["modelos"].items()}, r["escolhido"])
    elif a.comando == "carregar":
        if not a.org:
            p.error("informe --org")
        print(crm.carregar(a.org, RAIZ / "saida"))
    else:
        graficos.todos(RAIZ / "imagens")
        (RAIZ / "docs/resultados.md").write_text(resultados_md(), encoding="utf-8", newline="\n")
        (RAIZ / "entregas").mkdir(exist_ok=True)
        crm.lista().to_csv(RAIZ / "entregas/score_dos_leads.csv", index=False, encoding="utf-8", lineterminator="\n")


if __name__ == "__main__":
    main()
