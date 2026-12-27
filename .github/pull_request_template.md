## Summary

<!-- Describe what changed and why. Link related issues. -->

## Change type

- [ ] Bug fix
- [ ] New feature
- [ ] Security improvement
- [ ] Performance / reliability improvement
- [ ] Documentation
- [ ] Refactor / maintenance

## AI fraud-detection impact

- [ ] No change to fraud scoring, model behavior, or decision thresholds
- [ ] Changes fraud scoring, model behavior, prompts, features, or thresholds (explain below)
- [ ] Changes transaction/risk data collection, retention, or processing
- [ ] Changes an API contract or integration

**Model / rules / prompt changes:**  
<!-- Explain expected impact, validation data, false-positive/false-negative considerations, and rollback plan. -->

## Security and privacy checklist

- [ ] Input is validated and normalized at trust boundaries.
- [ ] Authentication, authorization, rate limits, and abuse protections remain effective.
- [ ] No secrets, credentials, tokens, or sensitive customer/transaction data are committed.
- [ ] Logs and audit events avoid exposing secrets or unnecessary personal/financial data.
- [ ] Database access, queries, and external service calls are safe and bounded.
- [ ] Dependencies and configuration changes have been reviewed.
- [ ] Errors do not disclose internal details or sensitive information.
- [ ] Security-sensitive changes include tests and relevant documentation.

## Testing and quality

- [ ] Tests added or updated.
- [ ] `pytest` passes.
- [ ] Python compilation / import checks pass.
- [ ] Bandit security scan passes (or findings are explained).
- [ ] Gitleaks secret scan passes.
- [ ] CodeQL checks pass (Python and GitHub Actions), where applicable.
- [ ] Relevant integration, API, and regression tests pass.
- [ ] No unrelated test or lint failures are introduced.

**Commands / evidence:**  
<!-- Paste commands and concise results. -->

## Operations and compatibility

- [ ] API and data compatibility considered.
- [ ] Database migrations are backward-compatible and documented, if applicable.
- [ ] Configuration / environment variables are documented.
- [ ] Monitoring, auditability, and failure handling are addressed.
- [ ] Deployment and rollback steps are documented for risky changes.

## Documentation

- [ ] README / API docs / runbooks updated where needed.
- [ ] Accessibility impact reviewed where user-facing interfaces change.

## Screenshots or API examples

<!-- Add before/after screenshots, sanitized request/response examples, or write N/A. Never include real customer data. -->

## Reviewer notes

<!-- Call out areas needing special attention. -->
