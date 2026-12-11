# Decisões

## O que foi decidido

| Decisão | Motivo |
| --- | --- |
| Protocolo commitado antes de qualquer modelo ([protocolo.md](protocolo.md)) | split no tempo, regra de escolha e teste fechado não podem mudar depois de ver o resultado |
| Split no tempo, com 3 meses de folga entre treino e teste | o rótulo de 90 dias do fim do treino não pode vazar para o teste |
| Logística, e não XGBoost | diferença de AUC (0,0010) menor que o erro padrão (0,0027); pela regra, fica o mais simples |
| SHAP com 3 motivos por lead | o vendedor precisa saber por que ligar, em português |
| Cortes de Quente e Morno fixados no treino (31% e 16%) | a faixa significa a mesma chance em qualquer dia |
| **Score do CRM é a chance de hoje** (desvio 1) | lead parado há semanas não tem a chance que tinha na entrada |
| Carga pela CLI do Salesforce (Bulk API), com permissão só durante a carga | vendas lê o score; só a carga grava |

## Alternativas e custo

| Pergunta | Escolhido | Alternativas | O que custou a escolha |
| --- | --- | --- | --- |
| Modelo | regressão logística | XGBoost (empatou); rede neural | Perde interação que o gerador não tem. Com dado real, refazer a comparação |
| Validação | 5 dobras no tempo | k-fold aleatório | Menos dados por dobra; em troca, não treina com o futuro |
| Chance de lead em aberto | chance da entrada corrigida pela demora até converter (Bayes) | modelo de sobrevivência com entradas (Cox); retreinar com a idade como entrada; tirar o lead da lista aos 30 dias | Supõe que a demora não depende do lead. No gerador é verdade (sorteio à parte); em dado real, conferir. Cox mediria isso, mas é mais uma peça para manter |
| Faixas | cortes absolutos do treino | 20% de cima da lista de hoje, seja qual for a chance | Hoje só 20 leads são Quentes. Os 20% relativos dariam 140, com chance bem menor, e a faixa mudaria de sentido todo dia |
| Explicação | SHAP por entrada | coeficientes da logística; LIME | SHAP também vale para o XGBoost; os coeficientes não somam por lead com as categorias |

## Desvios

1. **O CRM recebia a chance na entrada, mesmo de lead parado há semanas.** O score é a chance de converter em 90
   dias, mas quem converte converte cedo (mediana de 17 dias; aos 60 dias, só 1,6% dos que vão converter ainda não
   converteram). Na lista de 697 leads em aberto, 21 dos 89 Quentes estavam abertos há mais de 60 dias. Medido em 6
   fotos mensais de 2026, fora do treino (3.496 leads em aberto, 200 conversões depois da foto):

   | Score | AUC | Conversões nos 20% de cima | Os 20% prometem | Os 20% convertem |
   | --- | ---: | ---: | ---: | ---: |
   | chance na entrada (como era) | 0,700 | 42,5% | 42,5% | 12,2% |
   | chance de hoje (como ficou) | 0,878 | 69,0% | 23,0% | 19,7% |

   Na lista atual: Quentes de 89 para 20; conversões esperadas de 124 para 36. O achado foi commitado como teste xfail
   antes do conserto.
2. **A org recebeu a chance de hoje em 11/12/2026, com o OK do dono.** Carga de 697 leads, 0 falhas, 697 de 697 iguais à
   lista. Os 20 Quentes já tinham tarefa da carga de 02/12, e o Flow não repetiu nenhuma. Ficaram 69 tarefas abertas de
   leads que deixaram de ser Quentes: o Flow não fecha tarefa quando o lead sai da faixa.
