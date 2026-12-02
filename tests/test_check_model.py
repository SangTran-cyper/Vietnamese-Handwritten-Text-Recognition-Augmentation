import os, sys, types, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.check_model import find_attr, probe


class _Strict:
    """Raises AttributeError for missing attributes, like the real config in the user's error."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


class T(unittest.TestCase):
    def test_find_attr_multiple_places(self):
        cfg = _Strict(decoder=_Strict(pad_token_id=1))
        cfg.encoder = _Strict()
        m = types.SimpleNamespace(config=cfg, generation_config=_Strict(decoder_start_token_id=2), decoder=None)
        self.assertEqual(find_attr(m, "decoder_start_token_id"), {"generation_config": 2})
        self.assertEqual(find_attr(m, "pad_token_id"), {"config.decoder": 1})
        self.assertIsNone(find_attr(m, "does_not_exist"))

    def test_probe_records_error(self):
        R = {}
        probe(R, "x", lambda: 1 / 0)
        self.assertFalse(R["x"]["ok"]); self.assertIn("ZeroDivisionError", R["x"]["error"])
        probe(R, "y", lambda: 5)
        self.assertTrue(R["y"]["ok"])


if __name__ == "__main__":
    unittest.main()
