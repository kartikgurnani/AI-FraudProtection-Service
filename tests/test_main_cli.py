"""Unit tests for backend/main.py CLI helpers and detection workflow."""

from pathlib import Path
import sys

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main as cli_main  # noqa: E402


class _FakeILoc:
    def __init__(self, frame):
        self._frame = frame

    def __getitem__(self, selector):
        if isinstance(selector, slice):
            return _FakeFrame(self._frame.rows[selector], list(self._frame.columns))
        return _FakeFrame(
            [self._frame.rows[i] for i in selector],
            list(self._frame.columns),
        )


class _FakeFrame:
    """Minimal DataFrame stand-in so tests run without pandas installed."""

    def __init__(self, rows, columns):
        self.rows = [dict(row) for row in rows]
        self.columns = list(columns)
        self.iloc = _FakeILoc(self)

    def dropna(self):
        cleaned = [
            row
            for row in self.rows
            if all(row.get(col) is not None for col in self.columns)
        ]
        return _FakeFrame(cleaned, self.columns)

    def drop(self, columns):
        remaining = [col for col in self.columns if col not in columns]
        rows = [{col: row[col] for col in remaining} for row in self.rows]
        return _FakeFrame(rows, remaining)

    def copy(self):
        return _FakeFrame(self.rows, self.columns)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        if isinstance(key, list):
            return _FakeFrame([{c: row[c] for c in key} for row in self.rows], key)
        return [row[key] for row in self.rows]

    def __setitem__(self, key, values):
        if key not in self.columns:
            self.columns.append(key)
        for idx, row in enumerate(self.rows):
            row[key] = values[idx]

    def to_csv(self, path, index=False):
        lines = [",".join(self.columns)]
        for row in self.rows:
            lines.append(",".join(str(row[col]) for col in self.columns))
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    def __str__(self):
        return f"_FakeFrame(rows={self.rows})"


class _IdentityScaler:
    def transform(self, frame):
        return frame.rows


class _ProbModel:
    def __init__(self, probs):
        self._probs = probs

    def predict_proba(self, _rows):
        return [[1.0 - p, p] for p in self._probs]


class _HardPredModel:
    def __init__(self, preds):
        self._preds = preds

    def predict(self, _rows):
        return list(self._preds)


def test_detect_fraud_with_probabilities_and_threshold():
    frame = _FakeFrame(
        [
            {"Time": 1, "Amount": 50.0, "Class": 0},
            {"Time": 2, "Amount": 200.0, "Class": 1},
            {"Time": 3, "Amount": 900.0, "Class": 1},
        ],
        ["Time", "Amount", "Class"],
    )
    model = _ProbModel([0.1, 0.55, 0.92])
    scaler = _IdentityScaler()

    count, flagged = cli_main.detect_fraud(model, scaler, frame, threshold=0.5)
    assert count == 2
    assert flagged["fraud_probability"] == [0.55, 0.92]
    assert flagged["risk_level"] == ["medium", "critical"]

    strict_count, strict_flagged = cli_main.detect_fraud(
        model, scaler, frame, threshold=0.8
    )
    assert strict_count == 1
    assert strict_flagged["Time"] == [3]


def test_detect_fraud_without_predict_proba_and_without_class_column():
    frame = _FakeFrame(
        [
            {"Time": 10, "Amount": 15.0},
            {"Time": 20, "Amount": 350.0},
        ],
        ["Time", "Amount"],
    )
    count, flagged = cli_main.detect_fraud(
        _HardPredModel([0, 1]), _IdentityScaler(), frame
    )
    assert count == 1
    assert flagged["Time"] == [20]


def test_build_parser_parses_all_cli_flags():
    parser = cli_main.build_parser()
    args = parser.parse_args(
        [
            "--input",
            "tx.csv",
            "--model",
            "m.pkl",
            "--scaler",
            "s.pkl",
            "--threshold",
            "0.75",
            "--output",
            "flagged.csv",
        ]
    )
    assert args.input_path == "tx.csv"
    assert args.model_path == "m.pkl"
    assert args.scaler_path == "s.pkl"
    assert args.threshold == 0.75
    assert args.output_path == "flagged.csv"


def test_main_exports_flagged_transactions_csv(tmp_path, monkeypatch, capsys):
    output_csv = tmp_path / "out" / "flagged.csv"
    sample_frame = _FakeFrame(
        [
            {"Time": 1, "Amount": 25.0, "Class": 0},
            {"Time": 2, "Amount": 400.0, "Class": 1},
        ],
        ["Time", "Amount", "Class"],
    )

    monkeypatch.setattr(
        cli_main, "load_model", lambda _p: (_ProbModel([0.1, 0.88]), "fake-model")
    )
    monkeypatch.setattr(
        cli_main, "load_scaler", lambda _p: (_IdentityScaler(), "fake-scaler")
    )
    monkeypatch.setattr(cli_main, "load_transactions", lambda _p: sample_frame)

    exit_code = cli_main.main(
        ["--input", "dummy.csv", "--threshold", "0.5", "--output", str(output_csv)]
    )
    assert exit_code == 0
    assert output_csv.is_file()
    content = output_csv.read_text(encoding="utf-8")
    assert "fraud_probability" in content
    assert "risk_level" in content
    assert "critical" in content
    stdout = capsys.readouterr().out
    assert "Total Fraudulent Transactions Detected: 1" in stdout


def test_main_returns_nonzero_on_invalid_threshold(capsys):
    exit_code = cli_main.main(["--input", "dummy.csv", "--threshold", "1.5"])
    assert exit_code == 1
    assert "threshold must be in (0.0, 1.0]" in capsys.readouterr().err


def test_load_transactions_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        cli_main.load_transactions(str(tmp_path / "does_not_exist.csv"))
