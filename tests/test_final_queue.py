import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from curvature_muon import final_queue as queue
from curvature_muon import production as prod
from curvature_muon.data import DATA, ROOT


@unittest.skipUnless((DATA / "meta.json").exists(), "Prepare Tiny Shakespeare first")
class FinalCampaignTests(unittest.TestCase):
    def test_policy_boundary_and_charges(self):
        torch.set_num_threads(2)
        config = queue.read(ROOT / "configs/tiny.json")
        config.update(n_layer=1, n_embd=16, n_head=2, block_size=8, batch_size=2, dropout=0)
        batches = prod.ProductionBatches(2, 8, "cpu")
        costs = prod.costs_for(config, batches)
        measurement = dict(status="ok", eta_raw=.09)
        for changes, applied, passes in (({}, .09, 2), ({"probe_stop": 500}, .02, 0),
                                         ({"late_cap_start": 500}, .02, 2)):
            trial = prod.Trial(dict(config, **changes), batches, "independent", 3, .02)
            trial.step = 450
            with patch("curvature_muon.budget.independent_probe", return_value=measurement):
                row = trial.train_step()
                self.assertEqual(row["lr"], .09)
                trial.step = 499
                trial.train_step()
                self.assertEqual(trial.lr, .09)
                predicted = prod.step_cost(trial, costs)
                row = trial.train_step()
                self.assertEqual(row["lr"], applied)
                self.assertEqual(row.get("probe_passes", 0), passes)
                self.assertEqual(prod.charged(trial, row, costs), predicted)
                self.assertEqual(predicted, costs.muon_update + passes*costs.probe_pass)
                self.assertEqual(trial.train_step()["lr"], applied)
                trial.step = 550
                self.assertEqual(trial.probe_due(), passes > 0)
        every100 = prod.Trial(dict(config, probe_every=100), batches, "independent", 3, .02)
        for step in (50, 100, 150, 200, 250, 300):
            every100.step = step
            self.assertEqual(every100.probe_due(), step % 100 == 0)

    def test_resolved_caps_and_full_core_entry_point(self):
        base = queue.read(ROOT / "configs/production.json")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            protocol = queue.large_protocol(base, 64, "cpu", folder)
            unit = queue.read(folder / "manifest/manifest.json")["costs"]["muon_update"]
            self.assertEqual(list(protocol["caps"].values()), [n*unit for n in (500, 1000, 2000)])
            config = queue.read(folder / "training.json")
            config.update(n_layer=1, n_embd=16, n_head=2, block_size=128, batch_size=2, probe_start=1, probe_every=2)
            quick = folder / "quick.json"
            quick.write_text(json.dumps(config))
            protocol.update(training_config=str(quick), seeds=[3], isolation_step=2)
            protocol["mechanism"].update(anchors=[2], fresh_batches=1, grid=[0., .02])
            _, _, costs, _ = prod.setup(protocol, "cpu")
            cap = 15*costs.tuning_validation + 40*costs.muon_update
            protocol["caps"] = dict(low=cap, middle=cap+costs.muon_update, high=cap+2*costs.muon_update)
            prod.run_core(protocol, "cpu", [3], folder / "core")
            queue.audit_core(protocol, folder / "core")
            rows = queue.read(folder / "core/endpoints.json")
            self.assertEqual(len(rows), 18)
            self.assertTrue(all(row["eligible"] for row in rows))

    def test_small_queue_saves_and_checks_pre500_states(self):
        base = queue.read(ROOT / "configs/production.json")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            config = queue.read(ROOT / "configs/wide.json")
            config.update(n_layer=1, n_embd=8, n_head=1, block_size=16, batch_size=2, threads=1)
            path = folder / "model.json"
            path.write_text(json.dumps(config))
            base.update(training_config=str(path), seeds=[3], extra_seeds=[])
            _, _, costs, _ = prod.setup(base, "cpu")
            unit = costs.muon_update
            base["caps"] = dict(low=495*unit, middle=525*unit, high=550*unit)
            queue.small_campaign(base, "cpu", folder)
            for arm in ("every50", "early_stop", "late_cap"):
                events = (folder / "seed3" / arm / "events.jsonl").read_text().splitlines()
                row = next(r for r in map(json.loads, events) if r["step"] == 500)
                if arm == "early_stop":
                    self.assertEqual((row["decision"], row["lr"], row["charge"]), ("reset_to_base", .02, unit))
                else:
                    self.assertGreater(row["charge"], unit)
                    if arm == "late_cap":
                        self.assertLessEqual(row["lr"], .02)
            self.assertEqual(len(queue.read(folder / "seed3/archive_comparison.json")), 6)
