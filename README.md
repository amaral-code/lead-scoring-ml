# Lead scoring com ML e volta ao Salesforce · NovaTech

[![CI](https://github.com/amaral-code/lead-scoring-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/amaral-code/lead-scoring-ml/actions/workflows/ci.yml) [![Release](https://github.com/amaral-code/lead-scoring-ml/actions/workflows/release.yml/badge.svg)](https://github.com/amaral-code/lead-scoring-ml/actions/workflows/release.yml)

[English](README.en.md)

Qual lead o vendedor liga primeiro? Um modelo dá a cada lead a chance de converter em 90 dias, explica o porquê em português e prepara o score para o [CRM no Salesforce](https://github.com/amaral-code/crm-sales-cloud-b2b) (projeto 02). Os leads são sintéticos, do [gerador](https://github.com/amaral-code/novatech-data-generator) (01); a NovaTech é fictícia. É o projeto 14 da série.

## Como explicar em 1 minuto

1. **Problema:** 697 leads em aberto e 15 vendedores. Sem ordem, um lead com 10% de chance recebe a mesma ligação que um com 40%.
2. **Decisão:** protocolo commitado antes de qualquer modelo; logística, porque empatou com o XGBoost; cortes de faixa fixos; o CRM recebe a chance de hoje, e não a da entrada. Alternativas e custo em [docs/decisoes.md](docs/decisoes.md).
3. **Engenharia:** split no tempo com folga, 5 dobras no tempo, teste de 2026 aberto uma vez, SHAP com 3 motivos em português, e a volta ao Salesforce: campos, lista, Flow e carga pela Bulk API com permissão só durante a carga.
4. **Prova:** no teste de 2026, AUC 0,716, e os 20% de maior score têm 41,5% das conversões. Na org, 697 de 697 leads gravados e 89 tarefas criadas pelo Flow, sem repetir.
5. **O que deu errado:** o CRM recebia a chance na entrada, até de lead parado há 60 dias. Quem converte converte cedo, então essa lista prometia 124 conversões, e a conta certa é 36. Com a chance de hoje, os 20% de cima pegam 69,0% das conversões, e não 42,5%.

## Onde ele entra

```mermaid
flowchart LR
    G["01 gerador<br/>leads e sinais"] --> T["treino até 09/2025<br/>5 dobras no tempo"]
    T --> M["logística<br/>+ SHAP"]
    M --> H["chance de hoje<br/>entrada × dias em aberto"]
    H --> C["02 CRM Salesforce<br/>score, faixa, motivos"]
    C --> F["Flow: tarefa<br/>para lead Quente"]
```

## O que rodou e onde

| Peça | Ferramenta | Onde roda | Por quê |
| --- | --- | --- | --- |
| Modelos | scikit-learn (logística), XGBoost | local e CI | comparação pela regra do protocolo |
| Explicação | SHAP | local e CI | 3 motivos por lead |
| Chance de hoje | Bayes com a demora até converter do treino | local e CI | lead parado perde chance |
| Metadados | Salesforce DX (campos, Flow, lista, permissões) | org Developer Edition | o score chega ao vendedor |
| Carga | CLI `sf` (Bulk API) | local, com login na org | 697 leads gravados |
| CI/CD | GitHub Actions | nuvem do GitHub | testes, release na tag, deploy de teste |

## Problema

São 697 leads em aberto e 15 vendedores. Sem ordem, um lead com 10% de chance recebe a mesma ligação que um com 40%.

## Solução

| Etapa | O que foi feito |
| --- | --- |
| Protocolo | split no tempo, regra de escolha e teste fechado, [commitados antes de qualquer modelo](docs/protocolo.md) |
| Baseline e XGBoost | regressão logística e XGBoost, 5 dobras no tempo, só no treino (4.741 leads) |
| Teste | 1.830 leads de 2026, abertos uma vez, com intervalo por bootstrap |
| Explicação | SHAP somado por entrada, com 3 motivos por lead |
| Chance de hoje | a chance da entrada corrigida pelos dias em aberto sem converter |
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
| Lista `Leads quentes` e 2 conjuntos de permissões | vendas lê; só a carga grava (a edição do número pelo vendedor, que vinha do projeto 02, foi retirada) |

Os 697 leads em aberto têm score em [`entregas/score_dos_leads.csv`](entregas/score_dos_leads.csv): **20 quentes, 42 mornos e 635 frios**, com 36 conversões esperadas. **Na org (Developer Edition), em 02/12/2026, com a chance da entrada (89 quentes):** 7 componentes implantados sem erro; 697 de 697 leads gravados, iguais à lista; o Flow criou 89 tarefas, uma por lead quente, com o dono e os motivos certos. Rodar a carga de novo não criou tarefa repetida. Quem gravou perdeu a permissão de gravação depois da carga.

## Lead parado perde chance

O score era a chance de converter em 90 dias, calculada na entrada. Mas quem converte converte cedo: mediana de 17 dias, e aos 60 dias só 1,6% dos que vão converter ainda não converteram. Um lead aberto há 60 dias recebia a mesma chance de um que chegou ontem; 21 dos 89 Quentes eram assim.

O [experimento](experimentos/leads_parados.py) tira 6 fotos da base, no fim de cada mês de 2026, fora do treino: 3.496 leads em aberto e 200 conversões depois da foto ([resultado](resultados/leads_parados.csv)).

| Score | AUC | Conversões nos 20% de cima | Os 20% prometem | Os 20% convertem |
| --- | ---: | ---: | ---: | ---: |
| chance na entrada (como era) | 0,700 | 42,5% | 42,5% | 12,2% |
| chance de hoje (como ficou) | 0,878 | 69,0% | 23,0% | 19,7% |

A chance de hoje é a da entrada corrigida por Bayes: dos leads que convertem, quantos ainda não tinham convertido com aquela idade. O vendedor também lê o motivo "aberto há N dias".

## Falhas e achados

| O que aconteceu | Como apareceu | O que mudou |
| --- | --- | --- |
| O CRM recebia a chance na entrada, até de lead parado há 60 dias | 6 fotos de 2026, 10/12; teste xfail antes do conserto | chance de hoje; Quentes de 89 para 20; conversões esperadas de 124 para 36 |
| A chance dos Quentes no teste saía 5,4 pontos acima da real | teste de 2026 | o score serve para ordenar; a promessa é a chance de hoje |
| XGBoost dava números diferentes no Windows e no Linux | CI, 02/12 | relatório comparado com tolerância de 0,002; logística idêntica |
| O vendedor podia editar o score | revisão do projeto 02 | permissão de edição retirada; só a carga grava |

## Limites

- **Os números do XGBoost mudam com o sistema:** o sorteio de linhas e colunas difere entre Windows e Linux (até 0,017 na captura). Os da logística são idênticos, e o CI confere que a escolha é a mesma.
- **SHAP é associação, não causa:** pedir demo acompanha a conversão; empurrar demo para todos não dá o mesmo efeito.
- **A org recebeu a chance de hoje em 11/12/2026:** 697 de 697 leads iguais à lista (20 Quentes, 42 Mornos, 635 Frios), sem falha, e a permissão de gravação retirada depois. Os 20 Quentes já tinham tarefa, então o Flow não criou nenhuma. **Ficaram 69 tarefas abertas de leads que deixaram de ser Quentes:** o Flow cria tarefa quando o lead vira Quente, mas não fecha quando ele deixa de ser.
- **A demora até converter é a mesma para todos.** No gerador, é sorteada à parte; em dado real, conferir se lead grande demora mais.
- **Hora dos eventos:** o gerador não grava quando a visita ou o e-mail aconteceu, então não dá para provar que tudo veio antes da conversão.
- **2026 não era desconhecido:** as taxas por canal do período inteiro já tinham aparecido em projetos anteriores. O que o protocolo protege é o desempenho dos modelos.

## CI/CD

| Workflow | Quando | O que faz |
| --- | --- | --- |
| CI | push e pull request | ruff, 16 testes, validação cruzada refeita, relatório e conversão dos metadados |
| Release | tag `v*` | refaz o score e o pacote do Salesforce e publica a release |
| Deploy | push em `force-app` | deploy de teste na org, se houver o segredo `SF_AUTH_URL`; implantar é manual |

## Como usar

```bash
python -m venv .venv
source .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q                            # 16 testes
python -m scoring validar            # validação cruzada, só treino
python -m scoring relatorio          # gráficos, resultados e a lista do CRM
python experimentos/leads_parados.py # chance da entrada contra a de hoje
python -m scoring carregar --org ALIAS   # grava na org; exige o deploy antes
```

Rotina e sintomas: [docs/runbook.md](docs/runbook.md).

## Licença

MIT
