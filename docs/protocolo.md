# Protocolo da avaliação

Commitado **antes** de ajustar qualquer modelo e antes de ler o rótulo de um lead de teste. O histórico
do Git mostra a ordem. O que vier a mudar depois vai para a seção "Desvios", no fim.

| Item | Decisão |
| --- | --- |
| Pergunta | Com o que se sabe de um lead, qual a chance de ele converter em até 90 dias? |
| Rótulo | `converted_date - created_date <= 90` dias. Lead com menos de 90 dias não tem rótulo e fica fora |
| Treino | leads criados antes de 01/10/2025 |
| Intervalo | 01/10/2025 a 31/12/2025 fica fora: em 01/01/2026 o rótulo deles ainda não existia |
| Teste | leads criados de 01/01/2026 a 01/09/2026. Aberto uma vez, depois da escolha |
| Entradas | setor, porte, cargo, canal, visitas ao site, e-mails abertos, webinar, pedido de demo |
| Proibidas | `status`, `converted_date`, conta, oportunidade e tudo que nasce depois da conversão; nome, e-mail, telefone; estado e vendedor |
| Candidatos | regressão logística (baseline) e XGBoost, com as grades em `scoring/modelos.py` |
| Validação | 5 dobras no tempo, só no treino; a métrica é a AUC ROC |
| Escolha | XGBoost só se a AUC média passar a da logística em mais de 1 erro padrão da diferença pareada entre as dobras. Senão, logística |
| No teste | AUC, precisão média, Brier e captura nos 20% de maior score, com IC 95% por bootstrap (2.000 reamostragens) |
| Faixas | Quente: os 20% de maior score no treino; Morno: os 30% seguintes; Frio: o resto. Cortes fixados no treino |

## O que já era conhecido

- O código do gerador, lido durante o projeto: a conversão sai de uma equação logística. Espera-se, então,
  que o XGBoost não ganhe da regressão logística.
- A taxa de conversão por canal da base inteira, 2026 incluído, apareceu nos projetos 01, 09 e 13. O teste
  não é de um período nunca visto; o que não foi visto é o desempenho de modelo nele.
- Na exploração deste projeto, as taxas por atributo foram vistas só no treino até 31/12/2025.

## Limite dos dados

O gerador não grava a hora de cada visita ou abertura de e-mail. As entradas são tratadas como
conhecidas antes da conversão, e isso não pode ser provado com estes dados.

## Desvios

Nenhum até este commit.
