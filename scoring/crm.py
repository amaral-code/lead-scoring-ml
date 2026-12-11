"""O score dos leads em aberto e a gravação no Salesforce pela CLI (Bulk API)."""
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd

from . import avaliacao as A
from . import dados as D
from . import explicacao as E

SF = shutil.which("sf") or "sf"


def lista() -> pd.DataFrame:
    """Um lead em aberto por linha, do maior score para o menor. Score = chance de converter de hoje até os 90 dias, de 0 a 100."""
    m, d = A.final(), D.abertos()
    idade = (D.FIM - d["created_date"]).dt.days.to_numpy()
    p = A.chance_hoje(A.prob(m, d), idade)      # a chance de hoje, e não a da entrada
    v = E.shap_por_entrada(m, d, D.treino())
    motivos = [(f"- aberto há {a} dias; " if a > 30 else "") + t for a, t in zip(idade, E.motivos(v, d))]
    out = pd.DataFrame({"ID_NovaTech__c": d["lead_id"], "Score_do_Lead__c": (p * 100).round().astype(int),
                        "Faixa_do_Score__c": A.faixa(p, *A.cortes(m)), "Motivos_do_Score__c": motivos, "_p": p})
    return out.sort_values(["_p", "ID_NovaTech__c"], ascending=[False, True], ignore_index=True).drop(columns="_p")


def _sf(*args, pasta: Path) -> dict:
    r = subprocess.run([SF, *args, "--json"], cwd=pasta, capture_output=True, text=True, encoding="utf-8", check=False)
    d = json.loads(r.stdout)
    if d.get("status") != 0 and d.get("name") != "FailedRecordDetailsError":
        raise RuntimeError(d.get("message"))
    return d


def consulta(org: str, soql: str, pasta: Path) -> list[dict]:
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "q.soql").write_text(soql, encoding="utf-8")
    return _sf("data", "query", "--file", "q.soql", "--target-org", org, pasta=pasta)["result"]["records"]


def carregar(org: str, pasta: Path) -> dict:
    """Atualiza só leads em aberto que já existem na org: nunca cria lead, nunca mexe em convertido."""
    na_org = {r["ID_NovaTech__c"]: r["Id"] for r in consulta(
        org, "SELECT Id, ID_NovaTech__c FROM Lead WHERE IsConverted = false AND Status IN ('Novo', 'Em qualificação') "
             "AND ID_NovaTech__c != null", pasta)}
    d = lista()
    d.insert(0, "Id", d["ID_NovaTech__c"].map(na_org))
    d = d.dropna(subset=["Id"]).drop(columns="ID_NovaTech__c")
    d["Score_Calculado_em__c"] = date.today().isoformat()
    d.to_csv(pasta / "score.csv", index=False, encoding="utf-8", lineterminator="\n")
    s = _sf("data", "update", "bulk", "--sobject", "Lead", "--file", "score.csv", "--target-org", org, "--wait", "30",
            "--line-ending", "LF", pasta=pasta)
    res = s.get("result") or {}
    job = (res.get("jobInfo") or {}).get("id") or res.get("jobId") or (s.get("data") or {}).get("jobId")
    r = _sf("data", "bulk", "results", "--job-id", job, "--target-org", org, pasta=pasta)["result"]
    return {"enviados": len(d), "processados": int(r["processedRecords"]), "falhas": int(r["failedRecords"])}
