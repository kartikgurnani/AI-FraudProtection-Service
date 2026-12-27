# Security Policy

## Supported versions

This repository currently supports security fixes on the `main` branch.
There are no separately maintained release branches at this time.

## Automated checks before merging

Every pull request targeting `main` runs the **PR security gates** workflow.
The workflow checks:

- **Unit tests:** runs the repository's pytest suite.
- **Python static security analysis:** runs Bandit against the backend and Kafka Python code, failing on medium/high severity findings.
- **Secret scanning:** scans the pull request for accidentally committed credentials and tokens using Gitleaks.
- **Python syntax:** compiles the backend, tests, and Kafka Python modules.

A pull request should not be merged until all required checks pass and the
changes have been reviewed. A green workflow run by itself does not replace
human review or runtime security testing.

### Repository settings required to block merges

To make these checks mandatory, configure GitHub branch protection for
`main` (Settings → Branches → Add branch protection rule, or Rulesets):

1. Require a pull request before merging.
2. Require the following status checks:
   - `PR security gates / tests`
   - `PR security gates / bandit`
   - `PR security gates / secret-scan`
3. Require branches to be up to date before merging.
4. Require at least one approving review, if the repository's collaboration
   model supports independent reviewers.
5. Block force pushes and deletion of `main`.

These repository-level protections must be enabled by an administrator; the
workflow file alone reports failures but cannot prevent a merge until the
status checks are required in branch protection.

## Dependency and action updates

Dependabot checks GitHub Actions dependencies weekly. Review and merge updates
through pull requests so the same checks run against them.

## Reporting a vulnerability

Please do not disclose exploitable vulnerabilities in public issues. Use
GitHub's **Security** tab and **Report a vulnerability** flow to submit a
private report when private vulnerability reporting is enabled. Include
reproduction steps, affected files or versions, and potential impact. If that
feature is unavailable, contact the repository owner privately through GitHub.

Reports will be acknowledged as soon as practical. The maintainers will
validate the report, assess severity, and coordinate a fix and disclosure
timeline with the reporter.
