import numpy as np

from epibench import pinn, runner

TINY = pinn.TrainingSettings(width=8, depth=1, collocation=16, adam_steps=20)


def test_run_all_saves_predictions_and_metrics_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    cells = [runner.Cell(3, 28, 0, arm, TINY) for arm in ("mlp", "lra")]
    runner.run_all(cells, "test", workers=2, log=lambda *_: None)

    rows = runner.load_metrics("test")
    assert sorted(r["arm"] for r in rows) == ["lra", "mlp"]
    for row in rows:
        assert row["finite"] and 0 <= row["e_l2"] and 0 <= row["e_linf"]
        assert set(row["compartments"]) == {"S", "Infected", "Removed"}
        saved = np.load(tmp_path / "test" / "predictions" / f"{row['key']}.npz")
        assert saved["prediction"].shape == saved["truth"].shape == (307, 3)
        assert len(saved["obs_times"]) == row["n_observations"] == 10
        # one checkpoint at the end (adam_steps 20 < CHECKPOINT_EVERY), equal to the result
        assert saved["checkpoint_steps"].tolist() == [20] and list(row["checkpoints"]) == ["20"]
        np.testing.assert_array_equal(saved["checkpoint_predictions"][-1], saved["prediction"])
        assert row["checkpoints"]["20"]["e_l2"] == row["e_l2"]

    messages = []
    runner.run_all(cells, "test", workers=2, log=messages.append)     # resume: nothing left
    assert messages == ["test: 2 cells, 0 to run"]


def test_cell_keys_are_unique_per_settings_label():
    a = runner.Cell(8, 7, 1, "lra")
    b = runner.Cell(8, 7, 1, "lra", label="w64")
    assert a.key == "rung8_delta7_seed1_lra" and b.key == "rung8_delta7_seed1_lra_w64"


def test_real_cells_run_and_save(tmp_path, monkeypatch, italy_data):
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    tiny = pinn.TrainingSettings(width=8, depth=1, collocation=16, adam_steps=20)
    cells = [runner.RealCell(28, 0, arm, tiny) for arm in ("mlp", "pinn")]
    runner.run_all(cells, "real", workers=2, log=lambda *_: None)
    rows = {r["arm"]: r for r in runner.load_metrics("real")}
    assert set(rows) == {"mlp", "pinn"}
    for row in rows.values():
        assert row["finite"] and row["n_reports"] == 11
        assert row["reconstruction"]["e_l2"] > 0 and row["forecast"]["e_l2"] > 0
        assert set(row["forecast"]["series"]) == {"home", "ward", "icu", "recovered", "deaths"}
        saved = np.load(tmp_path / "real" / "predictions" / f"{row['key']}.npz")
        assert saved["prediction"].shape == (367, 8) and saved["reported"].shape == (367, 5)
        assert saved["rates"].shape == (22, 17)
        assert saved["checkpoint_predictions"].shape == (1, 367, 8)
        assert row["checkpoints"]["20"]["forecast"]["e_l2"] == row["forecast"]["e_l2"]
    published = np.load(tmp_path / "real" / "predictions" / "delta28_seed0_mlp.npz")["rates"]
    learned = np.load(tmp_path / "real" / "predictions" / "delta28_seed0_pinn.npz")["rates"]
    assert not np.array_equal(published, learned)          # only the PINN learns rates


def test_real_cell_keys():
    assert runner.RealCell(7, 3, "pinn").key == "delta7_seed3_pinn"
    assert runner.RealCell(7, 0, "classical").key == "delta7_classical"
    assert runner.RealCell(7, 3, "pinn").settings.collocation == 367


def test_checkpoints_every_20k_in_an_80k_run():
    assert runner.CHECKPOINT_EVERY == 20000 and pinn.TrainingSettings().adam_steps == 80000


def test_sweeps_have_two_arms_and_budget_in_their_name():
    import importlib.util
    from epibench.paths import REPO_ROOT

    def load(name):
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "experiments" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    synthetic, real = load("reconstruction"), load("real_data")
    assert synthetic.EXPERIMENT == "reconstruction_80k" and real.EXPERIMENT == "real_data_80k_v2"
    assert {c.arm for c in synthetic.cells()} == {"mlp", "pinn"} and len(synthetic.cells()) == 720
    cells = real.cells()
    assert len(cells) == 105 and {c.arm for c in cells} == {"mlp", "pinn", "classical"}
    assert all(c.settings.collocation == 367 for c in cells)


def test_resume_reruns_cells_left_broken_by_a_crash(tmp_path, monkeypatch):
    """After a crash: a result without its metrics row, a damaged .npz and a row cut off
    mid-line are all run again; complete cells are kept."""
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    cells = [runner.Cell(3, 28, seed, "mlp", TINY) for seed in (0, 1, 2, 3)]
    runner.run_all(cells, "crash", workers=2, log=lambda *_: None)
    out = tmp_path / "crash"
    lines = (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    keep = [l for l in lines if '"seed": 0' in l or '"seed": 2' in l]
    cut = next(l for l in lines if '"seed": 3' in l)[:40]             # seed 3: row cut off
    (out / "metrics.jsonl").write_text("\n".join(keep) + "\n" + cut, encoding="utf-8")
    # seed 1: .npz exists but its row is missing; seed 2: row exists but .npz damaged
    (out / "predictions" / f"{cells[2].key}.npz").write_bytes(b"PK\x03\x04 broken")

    messages = []
    runner.run_all(cells, "crash", workers=2, log=messages.append)
    assert messages[0] == "crash: 4 cells, 3 to run"
    rows = runner.load_metrics("crash")
    assert sorted(r["seed"] for r in rows) == [0, 1, 2, 3]
    for cell in cells:
        np.load(out / "predictions" / f"{cell.key}.npz")["prediction"]
    assert not list((out / "predictions").glob("*.partial.npz"))
    messages = []
    runner.run_all(cells, "crash", workers=2, log=messages.append)
    assert messages == ["crash: 4 cells, 0 to run"]
