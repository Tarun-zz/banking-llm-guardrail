# deploy/

Not built yet. This directory will hold the production stack described in [DESIGN.md §1.3](../DESIGN.md):

- `Dockerfile.proxy`: multi-stage BGP v1 proxy image (also used as the Hugging Face Spaces image)
- `docker-compose.yml`: FastAPI proxy + ONNX Runtime + Redis 7 + mock banking upstream + Prometheus + Grafana
- `prometheus/prometheus.yml` and `grafana/provisioning/**`: scrape config, plus an auto-provisioned dashboard JSON

**Milestone:** Proxy & Deployment. The proxy will also ship an in-memory cache backend, so unit tests run without Docker or Redis (DECISIONS.md ADR-008).
