"""Protocolo, escolha, teste, explicação, lista do CRM e metadados."""
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from scoring import avaliacao as A
from scoring import crm
from scoring import dados as D
from scoring import explicacao as E
from scoring import modelos as M
from scoring.__main__ import resultados_md

FONTE = A.RAIZ / "force-app/main/default"
NS = {"m": "http://soap.sforce.com/2006/04/metadata"}


@pytest.fixture(scope="module")
def modelo():
    return A.final()


def test_split_no_tempo_com_intervalo():
    tr, te = D.treino(), D.teste()
    assert len(tr) == 4741 and len(te) == 1830
    # o rótulo de todo lead de treino já existia no primeiro dia do teste
    assert (tr["created_date"] + D.MATURIDADE < te["created_date"].min()).all()
    assert (te["created_date"] + D.MATURIDADE <= D.FIM).all()


def test_nenhuma_entrada_nasce_depois_da_conversao():
    assert not {"status", "converted_date", "rotulo", "lead_id", "owner_rep_id"} & set(D.ENTRADAS)


def test_rotulo_nao_muda_se_o_futuro_mudar():
    d = D.leads()
    tarde = (d["converted_date"] - d["created_date"]) > D.MATURIDADE
    assert tarde.sum() == 4 and (d.loc[tarde, "rotulo"].dropna() == 0).all()


def test_dobras_treinam_no_passado():
    from sklearn.model_selection import TimeSeriesSplit
    t = D.treino()
    for tr, va in TimeSeriesSplit(M.DOBRAS).split(t):
        assert t.loc[tr, "created_date"].max() <= t.loc[va, "created_date"].min()


def test_escolha_gravada_e_a_da_regra():
    e = A.ESCOLHA
    for nome, p, auc in (("logística", e["params"], e["auc_logistica"]), ("XGBoost", e["params_xgboost"], e["auc_xgboost"])):
        assert M.auc_por_dobra(M.FABRICA[nome][0], p, D.treino()).mean() == pytest.approx(auc, abs=0.003)
    assert e["escolhido"] == ("XGBoost" if e["diferenca"] > e["erro_padrao"] else "logística")


def test_numeros_do_teste(modelo):
    t = D.teste()
    m = A.metricas(t["rotulo"].to_numpy(), A.prob(modelo, t))
    assert round(m.loc["AUC", "valor"], 3) == 0.716 and round(m.loc["Captura nos 20%", "valor"], 3) == 0.415
    assert m.loc["AUC", "ic_baixo"] > 0.5


def test_faixas_em_ordem_e_com_chance_perto_da_real(modelo):
    t = D.teste()
    f = A.por_faixa(t["rotulo"].to_numpy(), A.prob(modelo, t), A.cortes(modelo))
    assert f["leads"].tolist() == [355, 583, 892] and f["taxa"].is_monotonic_decreasing
    assert (f["taxa"] - f["prevista"]).abs().max() < 0.06


def test_shap_soma_o_score(modelo):
    assert E.conferir_soma(modelo, D.teste(), D.treino()) < 1e-9


def test_shap_concorda_com_a_troca_de_uma_entrada(modelo):
    d = D.abertos().head(50).copy()
    a = E.shap_por_entrada(modelo, d.assign(requested_demo=0), D.treino())
    b = E.shap_por_entrada(modelo, d.assign(requested_demo=1), D.treino())
    assert (b["requested_demo"] > a["requested_demo"]).all()
    assert np.allclose(a.drop(columns="requested_demo"), b.drop(columns="requested_demo"))


def test_lista_do_crm_atual_e_dentro_das_regras():
    d = crm.lista()
    assert len(d) == 697 and d["ID_NovaTech__c"].is_unique
    assert d["Score_do_Lead__c"].between(0, 100).all() and (d["Motivos_do_Score__c"].str.len() <= 255).all()
    assert d["Faixa_do_Score__c"].value_counts().to_dict() == {"Frio": 395, "Morno": 213, "Quente": 89}
    pd.testing.assert_frame_equal(pd.read_csv(A.RAIZ / "entregas/score_dos_leads.csv"), d, check_dtype=False)


def _sem_xgboost(texto: str) -> list[str]:
    """As duas tabelas com coluna do XGBoost perdem a última coluna, e a linha da validação, o número dele."""
    out, corta = [], False
    for linha in texto.splitlines():
        if linha.startswith("|"):
            corta = corta or linha.endswith("XGBoost |")
            out.append(linha.rsplit("|", 2)[0] if corta else linha)
        else:
            corta = False
            out.append(linha)
    return out


def test_resultados_md_atual():
    # o sorteio de linhas e colunas do XGBoost depende do sistema: no Linux a captura muda até 0,017.
    # o modelo em uso, a logística, tem de sair idêntico em qualquer máquina
    salvo = (A.RAIZ / "docs/resultados.md").read_text(encoding="utf-8")
    assert _sem_xgboost(salvo) == _sem_xgboost(resultados_md())


def test_os_dois_modelos_concordam_nas_5_entradas_que_mais_pesam(modelo):
    tr = D.treino()
    tops = [set(E.importancia(E.shap_por_entrada(m, tr, tr)).index[:5]) for m in (modelo, A.xgb())]
    assert tops[0] == tops[1] == {"porte", "pedido de demo", "cargo", "canal", "setor"}


def test_flow_so_avisa_dono_pessoa_de_lead_aberto():
    r = ET.parse(FONTE / "flows/Priorizar_Lead_Quente.flow-meta.xml").getroot()
    f = r.find("m:start/m:filterFormula", NS).text
    for trecho in ("ISCHANGED", "IsConverted", 'LEFT({!$Record.OwnerId}, 3) = "005"', "NOT({!$Permission.Modo_Migracao})", "Em qualificação"):
        assert trecho in f
    assert r.find("m:status", NS).text == "Active"


def test_faixas_do_modelo_sao_as_da_lista_de_opcoes():
    r = ET.parse(FONTE / "objects/Lead/fields/Faixa_do_Score__c.field-meta.xml").getroot()
    assert {v.text for v in r.findall(".//m:value/m:fullName", NS)} == set(crm.lista()["Faixa_do_Score__c"])


def test_vendas_so_le_o_score():
    r = ET.parse(FONTE / "permissionsets/NovaTech_Score_Leitura.permissionset-meta.xml").getroot()
    assert {e.text for e in r.findall(".//m:editable", NS)} == {"false"}


@pytest.mark.xfail(strict=True, reason="achado: o CRM recebe a chance na entrada, mesmo de lead parado há semanas")
def test_score_do_crm_desconta_o_tempo_em_aberto():
    # quem converte converte cedo (mediana de 17 dias); aberto há mais de 60 dias, sobra 1,6% da chance de entrada
    d = crm.lista().merge(D.abertos()[["lead_id", "created_date"]], left_on="ID_NovaTech__c", right_on="lead_id")
    velho = (D.FIM - d["created_date"]).dt.days > 60
    assert not (velho & (d["Faixa_do_Score__c"] == "Quente")).any()
    assert d["Score_do_Lead__c"].sum() / 100 < 40      # conversões esperadas dos 697: 36, e não 124
