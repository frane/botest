"""The step that decides which languages ship must not be able to say yes by accident."""

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "apply_gates", Path(__file__).resolve().parents[2] / "eval" / "apply_gates.py"
)
apply_gates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(apply_gates)


REPORT = """# botest smoke eval

## Gates

| lang | doc AUROC (>= 0.93) | TPR at 5% FPR | sentence ECE (< 0.1) | sentence AUROC, proxy (> 0.85) | verdict |
|---|---|---|---|---|---|
| {lang} | {auroc} | {tpr} | 0.006 pass | 0.976 pass | {verdict} |

False positives are the human rows of the domain table above.
"""


def write_report(dirpath: Path, lang: str, auroc: str, verdict: str, tpr: str = "0.914") -> None:
    (dirpath / f"{lang}.md").write_text(REPORT.format(lang=lang, auroc=auroc, tpr=tpr, verdict=verdict))


def test_a_failing_language_loses_its_flag(tmp_path, capsys):
    reports = tmp_path / "r"
    reports.mkdir()
    write_report(reports, "de", "0.958 pass", "supported")
    write_report(reports, "ja", "0.858 FAIL", "NOT SUPPORTED")
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"languages": {"de": {"calibrated": True}, "ja": {"calibrated": True}}}))

    apply_gates.main.__globals__["sys"].argv = ["apply_gates", str(reports), str(cal), "--write"]
    assert apply_gates.main() == 0
    got = json.loads(cal.read_text())["languages"]
    assert got["de"]["calibrated"] is True
    assert got["ja"]["calibrated"] is False


def test_a_language_with_no_report_is_not_supported(tmp_path):
    reports = tmp_path / "r"
    reports.mkdir()
    write_report(reports, "de", "0.958 pass", "supported")
    cal = tmp_path / "calibration.json"
    # Russian was never measured. Silence must not read as a pass.
    cal.write_text(json.dumps({"languages": {"de": {"calibrated": True}, "ru": {"calibrated": True}}}))

    apply_gates.main.__globals__["sys"].argv = ["apply_gates", str(reports), str(cal), "--write"]
    assert apply_gates.main() == 0
    got = json.loads(cal.read_text())["languages"]
    assert got["ru"]["calibrated"] is False


def test_a_dry_run_changes_nothing(tmp_path):
    reports = tmp_path / "r"
    reports.mkdir()
    write_report(reports, "ja", "0.858 FAIL", "NOT SUPPORTED")
    cal = tmp_path / "calibration.json"
    before = json.dumps({"languages": {"ja": {"calibrated": True}}})
    cal.write_text(before)

    apply_gates.main.__globals__["sys"].argv = ["apply_gates", str(reports), str(cal)]
    assert apply_gates.main() == 0
    assert cal.read_text() == before


def test_other_calibration_fields_survive(tmp_path):
    reports = tmp_path / "r"
    reports.mkdir()
    write_report(reports, "de", "0.958 pass", "supported")
    cal = tmp_path / "calibration.json"
    cal.write_text(
        json.dumps(
            {
                "version": "v1-r8",
                "fusion": {"features_in_score": False},
                "languages": {"de": {"calibrated": False, "temperature": 0.6786}},
            }
        )
    )

    apply_gates.main.__globals__["sys"].argv = ["apply_gates", str(reports), str(cal), "--write"]
    assert apply_gates.main() == 0
    got = json.loads(cal.read_text())
    assert got["version"] == "v1-r8"
    assert got["fusion"] == {"features_in_score": False}
    assert got["languages"]["de"] == {"calibrated": True, "temperature": 0.6786}
