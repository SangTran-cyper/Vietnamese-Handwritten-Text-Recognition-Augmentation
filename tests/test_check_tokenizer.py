import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.check_tokenizer import analyze


class StubTok:
    """STUB (not a real tokenizer): char-level; chars in `unsupported` map to <unk>=0."""
    unk_token_id = 0

    def __init__(self, unsupported=""):
        self.bad = set(unsupported)

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [1] + [0 if c in self.bad else ord(c) for c in text] + [2]}

    def decode(self, ids, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return "".join(chr(i) for i in ids if i > 2)


class T(unittest.TestCase):
    def test_all_ok(self):
        s, bl, bc = analyze(["Bản chất", 'a " b " c'], StubTok())
        self.assertEqual((s["n_bad_lines"], s["n_bad_chars"]), (0, 0))
        self.assertEqual(s["tokens_per_line"]["max"], 11)  # 9 chars + 2 special

    def test_unsupported_char_detected(self):
        s, bl, bc = analyze(["Bản chất", "abc"], StubTok(unsupported="ả"))
        self.assertEqual(s["n_bad_lines"], 1)
        self.assertEqual([c for c, _ in bc], ["ả"])


if __name__ == "__main__":
    unittest.main()
