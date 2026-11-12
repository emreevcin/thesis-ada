import json

import numpy as np
import pandas as pd
import pytest

from scripts.confirmation.analyze_share_response import AO, SPA, RUNS, summarize
from scripts.confirmation.run_share_sweep import read_saved_cell, selected_ids_hash


def test_replay_rejects_reordering_of_verified_ids(tmp_path):
    cell = tmp_path / "random/acquired_0002"
    ids = [9, 2]
    for regime, arm in ((SPA, "equal"), (SPA, "mis"), (SPA, "mis_split"), (AO, "equal")):
        trajectory = cell / regime / f"{arm}_lr_0.0003"
        trajectory.mkdir(parents=True)
        (trajectory / "complete.json").write_text(json.dumps(
            {"provenance": {"selected_ids_sha256": selected_ids_hash(ids)}}))
    selection = cell / "selection.json"
    meta = {"trial": 1, "condition": "input_rho_0"}
    pool = np.array([2, 5, 9])
    record = dict(**meta, method="random", budget=2, pool_size=3, selected_ids=ids)
    selection.write_text(json.dumps(record))
    assert read_saved_cell(tmp_path, meta, "random", 2, pool)["ids"] == ids
    selection.write_text(json.dumps(dict(record, selected_ids=list(reversed(ids)))))
    with pytest.raises(ValueError, match="disagree"):
        read_saved_cell(tmp_path, meta, "random", 2, pool)


def test_hindsight_uses_accuracy_common_seeds_and_keeps_ties():
    rows, historical = [], {}
    accuracies = {"equal": .50, "share_010": .60, "share_025": .60, "share_050": .55,
                  "share_075": .57, "mis": .55, "mis_split": .54}
    shares = {"equal": .01, "share_010": .1, "share_025": .25, "share_050": .5,
              "share_075": .75, "mis": .32, "mis_split": .32}
    for trial in (1, 2, 3):
        historical[trial, "posterior_swap", "random", 25] = .02
        for regime, arm in RUNS:
            # Seed 3 is missing a grid score and cannot determine the common-seed winner.
            missing = trial == 3 and arm == "share_010"
            accuracy = .67 if regime == AO else accuracies[arm]
            if trial == 3 and arm == "share_075":
                accuracy = .99
            rows.append(dict(trial=trial, condition="posterior_swap", method="random", budget=25,
                             regime=regime, arm=arm, status="failed" if missing else "completed",
                             alpha=1.0 if regime == AO else shares[arm],
                             target_accuracy=np.nan if missing else accuracy, target_loss=1-accuracy))
    summaries, gaps = summarize(pd.DataFrame(rows), historical)
    assert set(gaps.best_grid_arm) == {"share_010", "share_025"}
    assert set(gaps.trial) == {1, 2}
    assert set(gaps.n_grid_pairs) == {2}
    np.testing.assert_allclose(sorted(set(gaps.best_minus_iw)), [.08, .23])
    contrast = summaries[(summaries.metric == "target_accuracy") & (summaries.contrast == "mis")
                         & (summaries.reference == "mis_split")].iloc[0]
    assert contrast.n_pairs == 3 and contrast.n_failed == 1
    assert contrast["mean"] == pytest.approx(.01)
    ratio = summaries[(summaries.metric == "target_accuracy")
                      & (summaries.contrast == "path_specific_ratio")].iloc[0]
    assert ratio["mean"] == pytest.approx(.8)
