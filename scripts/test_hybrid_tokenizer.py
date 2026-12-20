"""Unit tests for strict_tokenize in dist_assets/ruri_v3_hybrid_lite.py."""
from pathlib import Path
import sys
import unittest

DIST_ASSETS = Path(__file__).resolve().parent.parent / "dist_assets"
sys.path.insert(0, str(DIST_ASSETS))

from ruri_v3_hybrid_lite import strict_tokenize  # noqa: E402


class TestStrictTokenize(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(strict_tokenize(""), [])

    def test_single_hiragana_and_particles_excluded(self):
        self.assertEqual(strict_tokenize("の に は を が と で も へ"), [])
        self.assertEqual(strict_tokenize("これはテストです。"), ["テスト"])

    def test_two_char_kanji_kept_as_is(self):
        self.assertEqual(strict_tokenize("東京と大阪"), ["東京", "大阪"])

    def test_long_kanji_compound_emits_full_and_bigrams(self):
        tokens = strict_tokenize("日本語意味変化検出")
        self.assertEqual(
            tokens,
            [
                "日本語意味変化検出",
                "日本",
                "本語",
                "語意",
                "意味",
                "味変",
                "変化",
                "化検",
                "検出",
            ],
        )

    def test_three_char_kanji_emits_full_and_bigrams(self):
        self.assertEqual(strict_tokenize("最適化手法"), ["最適化手法", "最適", "適化", "化手", "手法"])

    def test_ascii_and_technical_tokens_preserved_and_lowercased(self):
        tokens = strict_tokenize("ONNX Runtime C++ v3.1 INT8_Wo_FP16")
        self.assertEqual(tokens, ["onnx", "runtime", "c++", "v3.1", "int8_wo_fp16"])

    def test_fullwidth_alphanumeric_normalized_by_nfkc(self):
        tokens = strict_tokenize("５Ｗ１Ｈの抽出")
        self.assertEqual(tokens, ["5w1h", "抽出"])

    def test_katakana_compound_kept_intact(self):
        self.assertEqual(strict_tokenize("ハイブリッド検索"), ["ハイブリッド", "検索"])

    def test_partial_compound_overlap_with_body_text(self):
        query_tokens = set(strict_tokenize("日本語意味変化検出"))
        body_tokens = set(strict_tokenize("日本語における意味変化の検出を行う。"))
        self.assertTrue({"日本", "意味", "変化", "検出"}.issubset(query_tokens & body_tokens))


if __name__ == "__main__":
    unittest.main()
