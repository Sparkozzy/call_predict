# Changelog - call_predict


## [2026-12-14] - PadronizaÁ„o de Health Checks (/health/live, /health/ready) e Heartbeat ARQ
- **O que mudou:**
  - Adicionados endpoints padronizados `GET /health/live` e `GET /health/ready` na API FastAPI.
  - Nos serviÁos com Worker ARQ, adicionado `cron_job` a cada 30s gravando `worker:heartbeat:<service>` no Redis (TTL 90s).
- **Motivo:** Permitir monitoramento profundo de APIs, Redis e Workers ARQ pelo `mindflow_sentinel`.
- **Usu·rio:** Ryan Ferrari (via Antigravity).

## [2026-12-14] - Observabilidade Sentinela e Healthcheck Real
- **O que mudou:** Adicionado global exception handler (_notify_sentinel) e timeout de 2s nas checagens do /health/ready.
- **Motivo:** Garantir notifica√ß√£o imediata ao Sentinela em erros 500 de entrada e detec√ß√£o real de indisponibilidade do Redis.
- **Usu√°rio:** Ryan (via Antigravity)

