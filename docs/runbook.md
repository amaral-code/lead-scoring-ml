# Runbook

## Rodar

```bash
pytest -q                                  # 16 testes (cerca de 4 min)
python -m scoring validar                  # validação cruzada, só treino
python -m scoring relatorio                # gráficos, docs/resultados.md e entregas/score_dos_leads.csv
python experimentos/leads_parados.py       # chance da entrada contra a de hoje, 6 fotos de 2026
python -m scoring carregar --org ALIAS     # grava na org; exige o deploy de force-app antes
```

## Rotina

- **Recalcule todo dia.** O score é a chance de hoje: muda com os dias em aberto, mesmo sem nenhum dado novo.
- **A carga é repetível.** Rodar de novo atualiza os mesmos leads; o Flow só cria tarefa quando o lead *passa* a
  Quente, então não repete tarefa.
- **Quem grava perde a permissão depois.** O conjunto `NovaTech_Score_Carga` é dado antes da carga e retirado depois.

## Algo mudou

| Sintoma | O que fazer |
| --- | --- |
| `test_resultados_md_atual` falhou | rode `python -m scoring relatorio` e confira o diff; o XGBoost tem tolerância de 0,002 entre sistemas |
| Muitos Quentes de repente | confira a idade dos leads: lead novo entra com a chance inteira; se for campanha nova, é esperado |
| Poucos Quentes | é o normal com a chance de hoje (20 de 697 em 30/11/2026). Não troque o corte para encher a lista |
| A conversão real dos Quentes cai abaixo de 25% | a demora até converter pode ter mudado: refaça `experimentos/leads_parados.py` |
| O deploy falhou no CI | o segredo `SF_AUTH_URL` não existe ou expirou; o deploy de teste é opcional |
