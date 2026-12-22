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
