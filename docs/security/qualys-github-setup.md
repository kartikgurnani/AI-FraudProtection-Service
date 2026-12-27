# Qualys GitHub configuration checklist

Before enabling the Qualys workflows, add the following repository-level configuration under **Settings → Secrets and variables → Actions**.

## WAS

Variables:
- `QUALYS_WAS_ENABLED=true`
- `QUALYS_API_SERVER=https://<your-qualys-api-server>`
- `QUALYS_WAS_AUTH_TYPE=OAUTH`
- `QUALYS_WAS_CLIENT_ID=<client-id>`
- `QUALYS_WAS_WEBAPP_ID=<web-app-id>`
- `QUALYS_WAS_SCAN_NAME=AI-FraudProtection-Service`

Secret:
- `QUALYS_WAS_CLIENT_SECRET`

## Container Security / QScanner

Variables:
- `QUALYS_POD=<your-qualys-pod>`
- `QUALYS_CLIENT_ID=<qscanner-cicd-client-id>`
- `QSCANNER_DOWNLOAD_URL=<HTTPS-download-script-url-from-Qualys>`

Secret:
- `QUALYS_CLIENT_SECRET`

Use a separate OAuth client/secret for WAS and QScanner. Give each only the module permissions it needs. Do not paste credentials into issues, PRs, workflow files, or chat.

## VMDR

No GitHub secret is needed for the agent rollout described in the integration guide. Generate host-specific Cloud Agent installers/activation keys in the Qualys tenant and deploy them through your approved infrastructure-management system. Never commit activation keys.

## Enablement

- [ ] Qualys subscriptions and API permissions confirmed for WAS, Container Security, and VMDR.
- [ ] Staging WAS application and authentication record configured.
- [ ] WAS workflow successfully run against staging.
- [ ] QScanner OAuth client configured and representative image scanned.
- [ ] Container registry credentials configured if the image is private.
- [ ] VMDR agents deployed to staging and assets visible/tagged in VMDR.
- [ ] Production scope and severity gates approved by the security/operations owner.
- [ ] Only then set `QUALYS_WAS_ENABLED=true` and schedule production scans.
