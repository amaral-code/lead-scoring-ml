# Lead scoring com ML e volta ao Salesforce · NovaTech

[![CI](https://github.com/amaral-code/lead-scoring-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/amaral-code/lead-scoring-ml/actions/workflows/ci.yml) [![Release](https://github.com/amaral-code/lead-scoring-ml/actions/workflows/release.yml/badge.svg)](https://github.com/amaral-code/lead-scoring-ml/actions/workflows/release.yml)

[English below](#english)

Qual lead o vendedor liga primeiro? Um modelo dá a cada lead a chance de converter em 90 dias, explica o porquê em português e prepara o score para o [CRM no Salesforce](https://github.com/amaral-code/crm-sales-cloud-b2b) (projeto 02). Os leads são sintéticos, do [gerador](https://github.com/amaral-code/novatech-data-generator) (01); a NovaTech é fictícia. É o projeto 14 da série.

## Problema

São 697 leads em aberto e 15 vendedores. Sem ordem, um lead com 10% de chance recebe a mesma ligação que um com 40%.

## Solução

| Etapa | O que foi feito |
| --- | --- |
| Protocolo | split no tempo, regra de escolha e teste fechado, [commitados antes de qualquer modelo](docs/protocolo.md) |
| Baseline e XGBoost | regressão logística e XGBoost, 5 dobras no tempo, só no treino (4.741 leads) |
| Teste | 1.830 leads de 2026, abertos uma vez, com intervalo por bootstrap |
| Explicação | SHAP somado por entrada, com 3 motivos por lead |
| Salesforce | score, faixa, motivos e data no lead; lista "Leads quentes"; Flow que cria a tarefa de ligar até o dia seguinte |

## Resultado

**O modelo simples venceu.** Na validação, 0,7315 de AUC na logística e 0,7325 no XGBoost: diferença de 0,0010, menor que o erro padrão (0,0027). Pela regra, fica a logística. Era o esperado: a conversão do gerador sai de uma equação logística.

| No teste de 2026 | Logística | IC 95% |
| --- | ---: | ---: |
| AUC | 0,716 | 0,686 a 0,746 |
| Conversões nos 20% de maior score | 41,5% | 37,5% a 45,9% |
| Brier | 0,144 | 0,134 a 0,154 |

**Ligar para os 20% de maior score alcança 41,5% das conversões**, o dobro de uma ordem qualquer.

![Ganho](imagens/3-ganho.png)

| Faixa no teste | Leads | Converteram | Previsto |
| --- | ---: | ---: | ---: |
| Quente | 355 | 42,8% | 48,2% |
| Morno | 583 | 23,2% | 22,5% |
| Frio | 892 | 10,0% | 10,0% |

A ordem funciona; **a chance dos quentes sai 5,4 pontos acima da real**, então o score serve para ordenar, e não para prometer.

![Faixas](imagens/2-faixas.png)

**O que pesa:** porte, pedido de demo, cargo, canal e setor, nesta ordem na logística. Os dois modelos concordam nos cinco.

![Importância](imagens/1-importancia.png)
![Um lead](imagens/4-um-lead.png)

## Salesforce

| Peça | O que faz |
| --- | --- |
| `Score_do_Lead__c` (projeto 02), `Faixa_do_Score__c`, `Motivos_do_Score__c`, `Score_Calculado_em__c` | o resultado do modelo no lead |
| Flow `Priorizar_Lead_Quente` | lead em aberto que passa a Quente: tarefa de prioridade alta para o dono, com os motivos |
| Lista `Leads quentes` e 2 conjuntos de permissões | vendas lê faixa, motivos e data; só a carga grava esses três |

Os 697 leads em aberto têm score em [`entregas/score_dos_leads.csv`](entregas/score_dos_leads.csv): 89 quentes, 213 mornos e 395 frios. **Na org (Developer Edition), em 02/12/2026:** 7 componentes implantados sem erro; 697 de 697 leads gravados, iguais à lista; o Flow criou 89 tarefas, uma por lead quente, com o dono e os motivos certos. Rodar a carga de novo não criou tarefa repetida. Quem gravou perdeu a permissão de gravação depois da carga.

## Limites

- **Os números do XGBoost mudam com o sistema:** o sorteio de linhas e colunas difere entre Windows e Linux (até 0,017 na captura). Os da logística são idênticos, e o CI confere que a escolha é a mesma.
- **SHAP é associação, não causa:** pedir demo acompanha a conversão; empurrar demo para todos não dá o mesmo efeito.
- **Lead em aberto há semanas:** o score é a chance na entrada. Quem já passou 60 dias sem converter tem menos chance que o score diz.
- **Hora dos eventos:** o gerador não grava quando a visita ou o e-mail aconteceu, então não dá para provar que tudo veio antes da conversão.
- **2026 não era desconhecido:** as taxas por canal do período inteiro já tinham aparecido em projetos anteriores. O que o protocolo protege é o desempenho dos modelos.
- **O vendedor ainda edita o número do score:** o conjunto `NovaTech_Vendas`, do projeto 02, dá edição em `Score_do_Lead__c`. A faixa, que dispara o Flow, ele só lê.

## CI/CD

| Workflow | Quando | O que faz |
| --- | --- | --- |
| CI | push e pull request | ruff, 15 testes, validação cruzada refeita, relatório e conversão dos metadados |
| Release | tag `v*` | refaz o score e o pacote do Salesforce e publica a release |
| Deploy | push em `force-app` | deploy de teste na org, se houver o segredo `SF_AUTH_URL`; implantar é manual |

## Como usar

```bash
python -m venv .venv
source .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python -m scoring validar            # validação cruzada, só treino
python -m scoring relatorio          # gráficos, resultados e a lista do CRM
python -m scoring carregar --org ALIAS   # grava na org; exige o deploy antes
```

---

## English

Lead scoring for NovaTech, a fictional B2B SaaS, on synthetic leads: probability of converting within 90 days, explained in plain language and prepared for Salesforce. Project 14 of a series.

**Solution.** A protocol committed before any model (time split, three-month gap, selection rule, sealed test); logistic regression vs XGBoost with 5 time folds on 4,741 training leads; SHAP per input; Salesforce fields, list view and a Flow that creates a next-day task for hot leads.

**Result.** Logistic regression was selected: validation AUC 0.7315 vs 0.7325, a gap smaller than its standard error. On 1,830 leads from 2026: **AUC 0.716 (95% CI 0.686 to 0.746)**, and the top 20% by score hold **41.5% of conversions**. Hot leads convert at 42.8% vs 48.2% predicted, so the score ranks better than it promises. **In the org (Developer Edition):** 7 components deployed, 697 of 697 leads scored, 89 tasks created by the Flow (one per hot lead) and none repeated on a second run. SHAP shows association, not cause.

## Licença · License

MIT
