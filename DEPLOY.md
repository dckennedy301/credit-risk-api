# Deployment

The demo has two parts:

| Part | Where | What |
|---|---|---|
| Demo and Model health pages | `https://credit.dckennedy.co.za` (Elitehost, static files) | `index.html` and `monitoring.html` from `src/credit_risk/static/`, pointed at the API's public URL |
| Scoring API | A home PC, in Docker, published with Tailscale Funnel | FastAPI + XGBoost model (`compose.yaml`, service `api`) |
| Daily scoring job | Same PC, second container | Simulated applications for monitoring (`compose.yaml`, service `monitor`) |

Why not run the API on Elitehost? Its shared-hosting CPUs don't support the
x86-64-v2 instruction set that current NumPy wheels require
(`RuntimeError: NumPy was built with baseline optimizations: (X86_V2)`), so the model
can't load there. Static files have no such limit.

When the PC is offline, the demo page says so, shows a saved example result, and checks
again every 30 seconds. The Model health page shows the snapshot `make site` saved.

## 1. API on the PC (Docker)

```bash
make up        # build the image, start the API on 127.0.0.1:8000 and the daily job
curl localhost:8000/health
curl -s localhost:8000/monitoring.json | head -c 300
```

Both containers share the `monitoring-data` volume, which holds the score log
(`/data/monitoring.db`). On first start the job back-fills 90 days of applications, then
checks every hour and scores each new day once. `docker logs credit-risk-monitor` shows it.
The volume survives rebuilds; `docker compose down -v` deletes it (the job then starts
the 90-day story again).

Docker must start on boot: `sudo systemctl enable docker`.
`make logs` follows the logs; `make down` stops it.

CORS only allows `https://credit.dckennedy.co.za` (`ALLOWED_ORIGINS` in `compose.yaml`),
and `/score` is limited to 60 requests a minute per visitor.

## 2. Publish it with Tailscale Funnel

One-off, in the Tailscale admin console:
1. **DNS** → enable **HTTPS certificates**.
2. **Access controls** → allow Funnel for this machine (the first `tailscale funnel`
   run prints a link that does this).

Then on the PC:

```bash
sudo tailscale funnel --bg 8000      # persists across reboots
tailscale funnel status
curl https://<machine>.<tailnet>.ts.net/health
```

## 3. Demo page on Elitehost

```bash
make site      # dist/credit-risk-site-YYYY-MM-DD.tar.gz, API URL baked in
# other URL: make site API_URL=https://<machine>.<tailnet>.ts.net/
```

In cPanel:
1. **Setup Python App**: delete any Python app on `credit.dckennedy.co.za` (it would
   take over the subdomain).
2. **Domains**: note the subdomain's document root.
3. **File Manager** → that folder → **Upload** the `.tar.gz` → **Extract** → delete the
   archive. Turn on **Settings → Show Hidden Files** to see `.htaccess`.
4. Make sure SSL is issued for the subdomain.

## Updating

- New model: `make challenger`, `make review`, and if every check passes `make promote`;
  then `make up` and `make site` (the site's charts and snapshot come from the live model).
  The previous model is archived in `models/archive/<version>/`: copy it back to roll back.
- API change: `make up`.
- Page change: `make site` (with the API running, so the monitoring snapshot is fresh),
  then upload and extract over the old files.
