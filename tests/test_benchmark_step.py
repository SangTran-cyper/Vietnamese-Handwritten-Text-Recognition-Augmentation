import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.benchmark_step import summarize


class T(unittest.TestCase):
    def test_epoch_estimate(self):
        r = summarize([dict(ok=True, samples_per_sec=10.0), dict(ok=False)], n_train=4433)
        self.assertAlmostEqual(r[0]["est_epoch_min"], round(4433 / 10 / 60, 1))
        self.assertNotIn("est_epoch_min", r[1])


if __name__ == "__main__":
    unittest.main()
