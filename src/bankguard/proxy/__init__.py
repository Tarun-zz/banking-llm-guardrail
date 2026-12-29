"""BGP v1 reverse proxy (Proxy & Deployment milestone).

Planned modules, following docs/PROTOCOL_SPEC.md:
- `app`         : FastAPI `/v1/chat/completions`, `/healthz`, `/metrics`
- `stream_guard`: holdback micro-buffer and sliding-window SSE interceptor (§4.3)
- `tool_guard`  : outbound tool_calls ABAC check and inbound role="tool" IPI scan (§4.2)
- `cache`       : `CacheBackend` protocol with Redis 7 and in-memory implementations (ADR-008)
"""
