"""Embedding (8k) / Reranker (2k・config駆動・3通り設定) / 長さソートバッチングのオフライン単体テスト。

巨大 ONNX ファイルやネットワーク接続なしで、モック InferenceSession とモック FastSBPTokenizer を用いて
max_length 制御・上限クランプ・バッチソート後の順序復元を検証します。
"""
import json
import os
import sys
import tempfile
import types
from unittest import mock

import numpy as np

# sentencepiece_lite 未導入環境でもテストを実行できるように軽量モックを注入
if "sentencepiece_lite" not in sys.modules:
    mock_spl = types.ModuleType("sentencepiece_lite")

    class _DummyFastSBPTokenizer:
        def __init__(self, fb_path: str):
            self.fb_path = fb_path

        def encode(self, text: str):
            # 空白区切りまたは文字単位で決定論的なトークン列を返す
            if not text:
                return []
            parts = text.split(" ")
            if len(parts) > 1:
                return [10 + (i % 100) for i, _ in enumerate(parts)]
            return [10 + (i % 100) for i in range(len(text))]

    mock_spl.FastSBPTokenizer = _DummyFastSBPTokenizer
    sys.modules["sentencepiece_lite"] = mock_spl

sys.path.insert(0, os.path.abspath("./dist_assets"))
import ruri_v3_lite as emb_mod  # noqa: E402
import ruri_v3_reranker_lite as rerank_mod  # noqa: E402


class _MockTokenizer:
    """テスト用トークナイザ: 'tok ' * N 形式の文字列から N 個のユニーク系トークンを返す"""

    def __init__(self, fb_path: str):
        self.fb_path = fb_path

    def encode(self, text: str):
        if not text:
            return []
        if text.startswith("ID:"):
            # "ID:<tag>:<count>" -> 先頭要素に tag を埋め込み、長さ count のトークン列を返す
            _, tag, count = text.split(":")
            n = int(count)
            tag_id = int(tag)
            return [tag_id] + [100 + i for i in range(max(0, n - 1))]
        return [10 + (i % 50) for i in range(len(text))]


class _MockOutput:
    def __init__(self, shape):
        self.shape = shape


class _MockEmbedSession:
    def __init__(self, dim: int = 8):
        self.dim = dim
        self.calls = []  # (batch_size, seq_len, first_body_tokens)

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def get_outputs(self):
        return [_MockOutput((None, None, self.dim))]

    def run(self, _output_names, feeds):
        input_ids = feeds["input_ids"]
        bs, seq_len = input_ids.shape
        # BOS の直後 (index 1) に埋め込んだ tag_id をそのまま埋め込み値に反映して順序復元を検証可能にする
        first_body = [int(input_ids[b, 1]) if seq_len > 1 else 0 for b in range(bs)]
        self.calls.append((bs, seq_len, first_body))
        out = np.zeros((bs, seq_len, self.dim), dtype=np.float32)
        for b, tag in enumerate(first_body):
            out[b, :, 0] = float(tag)
            out[b, :, 1] = 1.0
        return [out]


class _MockRerankSession:
    def __init__(self):
        self.calls = []

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _output_names, feeds):
        input_ids = feeds["input_ids"]
        bs, seq_len = input_ids.shape
        first_body = [int(input_ids[b, 1]) if seq_len > 1 else 0 for b in range(bs)]
        self.calls.append((bs, seq_len, first_body))
        logits = np.array([float(tag) * 0.1 for tag in first_body], dtype=np.float32)
        return [logits]


def _make_dummy_model_dir(tmpdir: str, fb_name: str, config: dict = None) -> str:
    d = os.path.join(tmpdir, "model")
    os.makedirs(d, exist_ok=True)
    for fname in ("model.onnx", "model_fp16.onnx", "model_int8_full.onnx", fb_name):
        with open(os.path.join(d, fname), "wb") as f:
            f.write(b"dummy")
    if config is not None:
        with open(os.path.join(d, "lite_config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f)
    return d


def test_embedding_max_length():
    with tempfile.TemporaryDirectory() as td:
        model_dir = _make_dummy_model_dir(td, "ruri_v3_30m.spm.fb", config=None)
        sess = _MockEmbedSession(dim=8)

        with mock.patch.object(emb_mod.spl, "FastSBPTokenizer", _MockTokenizer), \
             mock.patch.object(emb_mod.ort, "InferenceSession", return_value=sess), \
             mock.patch.object(emb_mod.ort, "get_available_providers", return_value=["CPUExecutionProvider"]):

            # 1. lite_config.json 無し時のデフォルトは 8192 (8k)
            m = emb_mod.RuriV3Lite(model_dir=model_dir, device="cpu")
            assert m.model_max_seq_length == 8192
            assert m.max_seq_length == 8192

            # 1000 トークンの入力が 512 で切り詰められないこと (BOS+EOS 含め 1002)
            m.encode(["ID:7:1000"])
            assert sess.calls[-1][1] == 1002, f"Expected seq_len=1002, got {sess.calls[-1][1]}"

            # 9000 トークンの入力は 8192 で切り詰められること
            m.encode(["ID:8:9000"])
            assert sess.calls[-1][1] == 8192, f"Expected seq_len=8192, got {sess.calls[-1][1]}"

            # 2. 3通りの個別設定 + 上限クランプ
            m_init = emb_mod.RuriV3Lite(model_dir=model_dir, device="cpu", max_seq_length=1024)
            assert m_init.max_seq_length == 1024
            m_init.encode(["ID:9:2000"])
            assert sess.calls[-1][1] == 1024

            m_init.max_seq_length = 256
            m_init.encode(["ID:9:2000"])
            assert sess.calls[-1][1] == 256

            m_init.encode(["ID:9:2000"], max_length=128)
            assert sess.calls[-1][1] == 128

            # 上限超えは 8192 にクランプ
            m_init.encode(["ID:9:9000"], max_length=16384)
            assert sess.calls[-1][1] == 8192

            # 不正値は ValueError
            for bad in (0, -10):
                try:
                    m_init.encode(["hello"], max_length=bad)
                    raise AssertionError(f"Expected ValueError for max_length={bad}")
                except ValueError:
                    pass

            # 3. 長さソートバッチングと順序復元 (batch_size=2, 混在4件)
            sess.calls.clear()
            inputs = ["ID:1:10", "ID:2:500", "ID:3:20", "ID:4:600"]
            embs = m.encode(inputs, batch_size=2, normalize_embeddings=False)
            assert embs.shape == (4, 8)
            # 降順ソートによりバッチ1は [600, 500] (seq_len=602)、バッチ2は [20, 10] (seq_len=22)
            assert sess.calls[0][1] == 602
            assert sess.calls[1][1] == 22
            # 返却順序は元の [1, 2, 3, 4] と一致
            assert [int(round(embs[i, 0])) for i in range(4)] == [1, 2, 3, 4]

        # 4. lite_config.json で max_seq_length=512 (E5 相当) の場合
        e5_dir = _make_dummy_model_dir(os.path.join(td, "e5"), "multilingual_e5_base.spm.fb", config={"max_seq_length": 512})
        sess_e5 = _MockEmbedSession(dim=8)
        with mock.patch.object(emb_mod.spl, "FastSBPTokenizer", _MockTokenizer), \
             mock.patch.object(emb_mod.ort, "InferenceSession", return_value=sess_e5), \
             mock.patch.object(emb_mod.ort, "get_available_providers", return_value=["CPUExecutionProvider"]):
            e5 = emb_mod.RuriV3Lite(model_dir=e5_dir, device="cpu")
            assert e5.max_seq_length == 512
            e5.encode(["ID:5:1000"], max_length=8192)
            assert sess_e5.calls[-1][1] == 512


def test_reranker_max_length():
    with tempfile.TemporaryDirectory() as td:
        model_dir = _make_dummy_model_dir(td, "ruri_v3_reranker_310m.spm.fb", config=None)
        sess = _MockRerankSession()

        with mock.patch.object(rerank_mod.spl, "FastSBPTokenizer", _MockTokenizer), \
             mock.patch.object(rerank_mod.ort, "InferenceSession", return_value=sess), \
             mock.patch.object(rerank_mod.ort, "get_available_providers", return_value=["CPUExecutionProvider"]):

            # 1. lite_config.json 無し時のデフォルトは 2048 (2k), 上限 8192
            r = rerank_mod.RuriV3RerankerLite(model_dir=model_dir, device="cpu")
            assert r.model_max_length == 8192
            assert r.max_length == 2048

            # 3000 トークンのドキュメントは 2048 で切り詰められる (BOS/EOS 4個含む)
            r.score([("ID:1:10", "ID:2:3000")], normalize=False)
            assert sess.calls[-1][1] == 2048

            # 2. 3通りの個別設定
            # (a) 初期化時
            r_init = rerank_mod.RuriV3RerankerLite(model_dir=model_dir, device="cpu", max_length=1024)
            assert r_init.max_length == 1024
            r_init.score([("ID:1:10", "ID:2:3000")], normalize=False)
            assert sess.calls[-1][1] == 1024

            # (b) 属性変更
            r_init.max_length = 4096
            r_init.score([("ID:1:10", "ID:2:5000")], normalize=False)
            assert sess.calls[-1][1] == 4096

            # (c) 呼び出し時上書き
            r_init.score([("ID:1:10", "ID:2:5000")], max_length=512, normalize=False)
            assert sess.calls[-1][1] == 512
            r_init.rerank("ID:1:10", ["ID:2:5000"], max_length=8192, normalize=False)
            assert sess.calls[-1][1] == 5014  # 10 + 5000 + 4

            # 上限 (8192) 超えはクランプ
            r_init.score([("ID:1:10", "ID:2:9000")], max_length=16384, normalize=False)
            assert sess.calls[-1][1] == 8192

            # 不正値は ValueError
            for bad in (0, -5):
                try:
                    r_init.score([("q", "d")], max_length=bad)
                    raise AssertionError(f"Expected ValueError for max_length={bad}")
                except ValueError:
                    pass

            # 3. 長さソートバッチングとスコア順序復元
            sess.calls.clear()
            pairs = [("ID:10:5", "ID:10:10"), ("ID:30:5", "ID:30:500"), ("ID:20:5", "ID:20:20"), ("ID:40:5", "ID:40:600")]
            scores = r.score(pairs, batch_size=2, normalize=False)
            assert scores.shape == (4,)
            assert sess.calls[0][1] == 5 + 600 + 4
            assert sess.calls[1][1] == 5 + 20 + 4
            assert np.allclose(scores, np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float32), atol=1e-6)

        # 4. lite_config.json で default_max_length と max_seq_length を制御
        cfg_dir = _make_dummy_model_dir(
            os.path.join(td, "cfg"),
            "ruri_v3_reranker_310m.spm.fb",
            config={"default_max_length": 1024, "max_seq_length": 4096},
        )
        sess_cfg = _MockRerankSession()
        with mock.patch.object(rerank_mod.spl, "FastSBPTokenizer", _MockTokenizer), \
             mock.patch.object(rerank_mod.ort, "InferenceSession", return_value=sess_cfg), \
             mock.patch.object(rerank_mod.ort, "get_available_providers", return_value=["CPUExecutionProvider"]):
            rc = rerank_mod.RuriV3RerankerLite(model_dir=cfg_dir, device="cpu")
            assert rc.max_length == 1024
            assert rc.model_max_length == 4096
            rc.score([("ID:1:10", "ID:2:6000")], max_length=8192, normalize=False)
            assert sess_cfg.calls[-1][1] == 4096


if __name__ == "__main__":
    test_embedding_max_length()
    print("[PASS] test_embedding_max_length")
    test_reranker_max_length()
    print("[PASS] test_reranker_max_length")
    print("All max_length tests passed!")
