import sys
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
HARNESS_DIR = REPO / "benchmarks" / "locomo_fact_recall"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import harness as H


class Problem18TiktokenContractTest(unittest.TestCase):
    def test_missing_tiktoken_raises_instead_of_chars_div_4(self):
        with mock.patch.object(H, "_enc", None):
            with self.assertRaises(RuntimeError) as ctx:
                H.ntokens("hello world")
        self.assertIn("tiktoken", str(ctx.exception))

    def test_readme_matches_no_fallback_behavior(self):
        readme = (HARNESS_DIR / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("falls back to chars/4", readme)
        self.assertIn("raises `RuntimeError`", readme)


if __name__ == "__main__":
    unittest.main()
