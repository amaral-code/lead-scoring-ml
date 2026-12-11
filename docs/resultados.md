# Resultados

Gerado por `python -m scoring relatorio`.

Treino: 4741 leads, 21,1% convertem em 90 dias. Teste: 1830 leads, 20,5%.

## Validação (só treino)

AUC média: logística 0,7315, XGBoost 0,7325; diferença 0,0010, erro padrão 0,0027. Escolhida: logística.

## Teste (IC 95% por bootstrap)

| Métrica | Logística (escolhida) | XGBoost |
| --- | ---: | ---: |
| AUC | 0,716 (0,686 a 0,746) | 0,717 (0,687 a 0,746) |
| Precisão média | 0,438 (0,387 a 0,492) | 0,423 (0,374 a 0,480) |
| Brier | 0,144 (0,134 a 0,154) | 0,145 (0,135 a 0,155) |
| Captura nos 20% | 0,415 (0,375 a 0,459) | 0,407 (0,369 a 0,453) |

## Faixas no teste

Cortes fixados no treino: Quente a partir de 31,2%, Morno a partir de 16,2%.

| Faixa | Leads | Convertem | Taxa | Prevista |
| --- | ---: | ---: | ---: | ---: |
| Quente | 355 | 152 | 42,8% | 48,2% |
| Morno | 583 | 135 | 23,2% | 22,5% |
| Frio | 892 | 89 | 10,0% | 10,0% |

## Peso de cada entrada (|SHAP| médio no treino)

| Entrada | Logística | XGBoost |
| --- | ---: | ---: |
| porte | 0,360 | 0,300 |
| pedido de demo | 0,355 | 0,367 |
| cargo | 0,325 | 0,285 |
| canal | 0,259 | 0,208 |
| setor | 0,231 | 0,196 |
| visitas ao site | 0,142 | 0,114 |
| webinar | 0,108 | 0,089 |
| e-mails abertos | 0,059 | 0,058 |

## Leads em aberto com score

O score é a chance de hoje: a chance da entrada corrigida pelos dias em aberto sem converter.

697: Quente 20, Morno 42, Frio 635. Conversões esperadas: 36 (pela chance da entrada seriam 124).
