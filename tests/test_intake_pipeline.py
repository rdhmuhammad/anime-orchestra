import copy
import json

import pytest

from layered_engine import contracts
from layered_engine.cli import main
from layered_engine.intake import pipeline
from layered_engine.project import read_history


def test_run_writes_valid_contracts(intake_done):
    pdir, truth, result = intake_done
    shots_doc = json.loads((pdir / "intake" / "shots.json").read_text())
    queue = json.loads((pdir / "intake" / "queue.json").read_text())
    assert contracts.validate_shots(shots_doc) == []
    assert contracts.validate_queue(queue, shots_doc) == []
    assert [s["status"] for s in shots_doc["shots"]] == [s["expect"] for s in truth["shots"]]
    run = [e for e in read_history(pdir) if e["event"] == "intake_run"][-1]
    assert run["accepted"] == 4 and run["rejected"] == 2 and run["inputs_hash"].startswith("sha256:")
    assert set(run["seconds"]) >= {"normalize", "shots", "camera", "holds", "storyboard", "chunks", "total"}


def test_summary_is_short_and_explains_rejects(intake_done):
    _, _, result = intake_done
    text = pipeline.summary(result)
    lines = text.splitlines()
    assert len(lines) <= 40
    assert "6 shots (4 accepted, 2 rejected)" in lines[0]
    assert any("REJECTED: pan 25% > 10%" in l for l in lines)
    assert any("REJECTED: background moving" in l for l in lines)
    assert any("chunk_01" in l for l in lines)


def test_summary_elides_accepted_rows_when_long(intake_done):
    _, _, result = intake_done
    big = copy.deepcopy(result)
    one = big["shots"]["shots"][0]
    big["shots"]["shots"] = [dict(one, id=f"shot_{i:03d}") for i in range(1, 200)] + [big["shots"]["shots"][2]]
    lines = pipeline.summary(big).splitlines()
    assert len(lines) <= 40
    assert any("REJECTED" in l for l in lines) and any("not listed" in l for l in lines)


def test_cli_run(intake_done, capsys):
    pdir, _, _ = intake_done
    assert main(["intake", "run", str(pdir)]) == 0
    assert "Intake: 6 shots" in capsys.readouterr().out


@pytest.fixture
def good(intake_done):
    _, _, result = intake_done
    return copy.deepcopy(result["shots"]), copy.deepcopy(result["queue"])


def test_validator_catches_gaps_and_missing_reasons(good):
    doc, _ = good
    doc["shots"][1]["start_f"] += 1
    doc["shots"][2].pop("reason")
    errs = contracts.validate_shots(doc)
    assert any("gap or overlap" in e for e in errs)
    assert any("rejected without a reason" in e for e in errs)


def test_validator_catches_missing_storyboard_and_pending(good):
    doc, _ = good
    doc["shots"][0].pop("storyboard")
    doc["shots"][1]["status"] = "pending"
    errs = contracts.validate_shots(doc)
    assert any("without a storyboard" in e for e in errs) and any("still pending" in e for e in errs)


def test_validator_catches_queue_errors(good):
    doc, queue = good
    queue["chunks"][0]["shots"].append("shot_003")  # a rejected shot
    queue["chunks"][0]["frames"] = 1
    errs = contracts.validate_queue(queue, doc)
    assert any("!= sum of its shots" in e for e in errs)
    assert any("!= selected shots" in e for e in errs)


def test_check_raises(good):
    doc, _ = good
    doc["shots"] = []
    with pytest.raises(contracts.ContractError):
        contracts.check(contracts.validate_shots(doc))
