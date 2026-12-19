import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from scripts.evaluate_persistence import compare

HEAD = "experiment,split,frame,saturation_t,saturation_next,prediction\n"
ROWS = "A,test,1,.5,.75,.5\nB,test,0,.5,0,0\nA,test,0,.25,.5,.5\nX,train,0,0,.5,1\n"


class EvaluationTests(unittest.TestCase):
    def test_cli_and_averages(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "input.csv")
            path.write_text(HEAD + ROWS, encoding="utf-8-sig")
            script = Path(__file__).resolve().parents[1] / "scripts/evaluate_persistence.py"
            proc = subprocess.run([sys.executable, str(script), str(path)], check=True,
                                  capture_output=True, text=True)
        out = json.loads(proc.stdout)
        self.assertEqual((out["n_steps"], out["n_experiments"]), (3, 2))
        self.assertAlmostEqual(out["micro_by_step"]["persistence"]["mse"], .125)
        self.assertAlmostEqual(out["micro_by_step"]["model"]["mae"], .25/3)
        self.assertAlmostEqual(out["macro_by_experiment"]["model"]["mae"], .0625)

    def test_no_pair_is_imputed_across_gaps(self):
        out = compare(io.StringIO(HEAD+"A,test,0,0,0,0\nA,test,4,1,1,1\n"))
        self.assertEqual(out["n_steps"], 2)

    def test_reject_invalid_manifest(self):
        for extra in ["A,train,2,.75,.8,.8", "A,test,1,.5,.75,.75",
                      "A,test,2,.7,.8,.8", "Z,test,0,0,nan,.8",
                      "Z,test,-1,0,1,1", "Z,test,0,0,1,2", "Z,test,0,0,1",
                      "Z,test,0,0,1,1,unexpected"]:
            with self.subTest(row=extra), self.assertRaises(ValueError):
                compare(io.StringIO(HEAD + ROWS + extra))

    def test_empty_selected_split(self):
        with self.assertRaisesRegex(ValueError, "no observations"):
            compare(io.StringIO(HEAD + ROWS), "validation")
