## Stability and security hardening

- Bound CSV/Excel and training uploads with configurable `MAX_UPLOAD_BYTES` (10 MiB default).
- Reuse a bounded MongoDB connection pool and cache SQL schema initialization.
- Validate fraud-training class counts and fit preprocessing only on training data.
- Return generic server errors instead of exposing internal exception details.

# Changelog

## Unreleased

### Documentation

- Corrected repository setup instructions to use the current
  `AI-FraudProtection-Service` clone path.
- Replaced nonexistent `client`, `server`, `kafka` and `requirements.txt`
  setup paths with the checked-in `backend/`, `Kafka/`, `docker/`, and
  dependency command.
- Added the actual `log_test3.py` training command and Kafka producer/consumer
  entry points.
- Clarified that the repository currently does not contain a React dashboard
  or chatbot implementation.
- Updated `backend/log_test3.py` to accept a CSV path as a command-line argument
  while retaining the interactive prompt fallback.
- Prevented `backend/log_test3.py` from deleting the source CSV after training.

### Added

- Added `backend/risk_scoring.py` providing reusable probability/threshold
  validation, risk-tier classification (`low`/`medium`/`high`/`critical`), and
  explainable rule-based flags (high/negative amounts, extreme PCA magnitudes).
- Added `GET /health`, `GET /models/status`, and real-time single-transaction
  `POST /predict/transaction/` endpoints to `backend/api.py`.
- Added unit tests under `tests/test_risk_scoring.py` and
  `tests/test_main_cli.py`.

### Changed

- Hardened `backend/main.py` (completing Part 3 of the High Priority fixes):
  guarded the missing legacy `model` import with default artifact lookup, added
  `argparse` flags (`--input`, `--model`, `--scaler`, `--threshold`,
  `--output`), attached `fraud_probability`/`risk_level` columns to flagged
  results, and added clean error handling with exit codes.


### Added — multi-database persistence

- Added optional fraud assessment persistence for PostgreSQL, MongoDB, and
  Google Cloud SQL for PostgreSQL.
- Added lazy database initialization, connection health settings, environment
  configuration, and privacy-conscious assessment records (no raw feature
  payloads are stored).
- Kept persistence disabled by default and made write failures non-blocking
  for real-time scoring.
- Documented backend-specific dependencies, environment variables, and
  Cloud SQL IAM/ADC setup.
- Added configuration and privacy regression tests.
