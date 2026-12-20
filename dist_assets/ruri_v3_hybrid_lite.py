"""ruri-v3-lite + bm25s 軽量ハイブリッド検索ラッパー (Zero-Torch・任意利用)

同一の ONNX Dense モデル (FP32 / FP16 / INT8_Wo_FP16) に、ノイズ除去済み日本語/英語
トークナイザによる BM25 (`bm25s`) を Dense 優勢で組み合わせる薄いラッパーです。
追加の ONNX ファイルを増やさず、`ruri-v3-70m (INT8_Wo_FP16)` + BM25 のような軽量構成で
上位サイズ単体に迫る検索精度を狙う用途に向いています。

依存パッケージ:
  - 必須: ruri_v3_lite の依存一式 (sentencepiece_lite, onnxruntime, numpy, huggingface_hub)
  - 追加: bm25s (`uv pip install bm25s`)

使用例:
    from ruri_v3_lite import RuriV3Lite
    from ruri_v3_hybrid_lite import RuriV3HybridLite

    embedder = RuriV3Lite(repo_id="Chottokun/ruri-v3-70m-lite", device="cpu", precision="int8_wo_fp16")
    hybrid = RuriV3HybridLite(embedder=embedder)
    hybrid.index([
        "自治体DX推進計画では情報システムの標準化が進められています。",
        "日本の首都は東京都です。",
        "ONNX Runtime による INT8 動的量子化で CPU 推論を高速化できます。",
    ])
    hits = hybrid.search("ONNX Runtime の INT8 量子化", top_k=2, mode="strict_w80")
"""
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# 1文字ひらがな・助詞・記号ノイズを除き、英数技術語・カタカナ語・漢字熟語を抽出する正規表現
STRICT_TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9_+#.-]{2,}|[\u30A0-\u30FFー]{2,}|[\u4E00-\u9FFF]{2,}"
)
_KANJI_ONLY_PATTERN = re.compile(r"^[\u4E00-\u9FFF]+$")


def strict_tokenize(text: str) -> List[str]:
    """BM25 用のノイズ除去済み日本語・英語トークナイザ。

    - Unicode NFKC 正規化により全角英数（例: `５Ｗ１Ｈ` -> `5w1h`）を保持する。
    - 英数字・記号付き技術語 (2文字以上)、カタカナ連続 (2文字以上)、漢字連続 (2文字以上) を抽出し、
      ASCII 部分は小文字化する。平仮名1文字や助詞による語彙一致ノイズを抑える。
    - 3文字以上の漢字複合語は、完全一致トークンを保持しつつ重複 bigram にも展開する
      （例: `意味変化検出` -> `意味変化検出`, `意味`, `味変`, `変化`, `化検`, `検出`）。
    """
    if not text:
        return []
    normalized = unicodedata.normalize("NFKC", text)
    tokens: List[str] = []
    for m in STRICT_TOKEN_PATTERN.finditer(normalized):
        tok = m.group(0).lower()
        if _KANJI_ONLY_PATTERN.match(tok) and len(tok) >= 3:
            tokens.append(tok)
            tokens.extend(tok[i : i + 2] for i in range(len(tok) - 1))
        else:
            tokens.append(tok)
    return tokens


class RuriV3HybridLite:
    """RuriV3Lite (Dense) + bm25s (Sparse) の Dense 優勢ハイブリッド検索クラス。"""

    def __init__(
        self,
        embedder: Optional[Any] = None,
        repo_id: str = "Chottokun/ruri-v3-70m-lite",
        model_dir: Optional[str] = None,
        device: str = "auto",
        precision: str = "auto",
        max_seq_length: Optional[int] = None,
        rrf_k: int = 60,
    ):
        if embedder is None:
            from ruri_v3_lite import RuriV3Lite

            embedder = RuriV3Lite(
                repo_id=repo_id,
                model_dir=model_dir,
                device=device,
                precision=precision,
                max_seq_length=max_seq_length,
            )
        self.embedder = embedder
        self.rrf_k = int(rrf_k)
        self.documents: List[str] = []
        self.doc_embeddings: Optional[np.ndarray] = None
        self._bm25 = None

    def index(
        self,
        documents: Sequence[str],
        batch_size: int = 64,
        max_length: Optional[int] = None,
    ) -> int:
        """文書群の Dense 埋め込みと BM25 インデックスを構築する。"""
        try:
            import bm25s
        except ImportError as exc:
            raise ImportError(
                "RuriV3HybridLite の利用には `bm25s` が必要です。`uv pip install bm25s` で導入してください。"
            ) from exc

        self.documents = list(documents)
        if not self.documents:
            self.doc_embeddings = np.empty((0, self.embedder.embedding_dim), dtype=np.float32)
            self._bm25 = None
            return 0

        self.doc_embeddings = self.embedder.encode_passages(
            self.documents,
            batch_size=batch_size,
            max_length=max_length,
            normalize_embeddings=True,
        ).astype(np.float32)

        corpus_tokens = [strict_tokenize(doc) for doc in self.documents]
        retriever = bm25s.BM25()
        retriever.index(corpus_tokens, show_progress=False)
        self._bm25 = retriever
        return len(self.documents)

    def _bm25_scores(self, query_tokens: List[str], num_docs: int) -> np.ndarray:
        scores = np.zeros(num_docs, dtype=np.float32)
        if not query_tokens or self._bm25 is None or num_docs == 0:
            return scores
        results, raw_scores = self._bm25.retrieve([query_tokens], k=num_docs, show_progress=False)
        doc_ids = np.asarray(results[0], dtype=np.int64)
        vals = np.asarray(raw_scores[0], dtype=np.float32)
        valid = (doc_ids >= 0) & (doc_ids < num_docs)
        scores[doc_ids[valid]] = vals[valid]
        return scores

    @staticmethod
    def _rank_array(scores: np.ndarray) -> np.ndarray:
        """スコア降順の 1-indexed 順位配列を返す。"""
        order = np.argsort(-scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=np.float32)
        ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float32)
        return ranks

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "strict_w80",
        dense_weight: float = 0.80,
        bm25_weight: float = 0.20,
        gate_bm25_min_score: float = 1.0,
        gate_dense_margin: float = 0.05,
        max_length: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """クエリに対してハイブリッド検索を実行する。

        Args:
            query: 検索クエリ文字列 (接頭辞なし。内部で encode_query を呼ぶ)
            top_k: 返却件数
            mode:
                - "strict_w80": Dense 優勢重み付き RRF (既定: dense=0.80, bm25=0.20)
                - "strict_gated": BM25 に明確な語彙ヒットがあり、かつ Dense 上位の信頼差が
                  小さい場合のみ BM25 を融合するゲート付き RRF (抽象言い換えクエリ向け)
                - "dense_only": Dense 単体検索
                - "bm25_only": BM25 単体検索
            dense_weight: RRF における Dense 側の重み (既定 0.80)
            bm25_weight: RRF における BM25 側の重み (既定 0.20)
            gate_bm25_min_score: strict_gated で BM25 を有効化する最小トップスコア
            gate_dense_margin: strict_gated で Dense 1位と2位の差がこの値以上なら Dense を優先
            max_length: クエリ埋め込み時の最大トークン長

        Returns:
            List[dict]: index, document, score, dense_score, bm25_score, used_bm25 を含む辞書のリスト
        """
        valid_modes = {"strict_w80", "strict_gated", "dense_only", "bm25_only"}
        if mode not in valid_modes:
            raise ValueError(f"未対応の mode です: {mode} (候補: {sorted(valid_modes)})")

        num_docs = len(self.documents)
        if num_docs == 0 or self.doc_embeddings is None:
            return []

        k = min(max(int(top_k), 1), num_docs)
        q_emb = self.embedder.encode_query(
            [query],
            max_length=max_length,
            normalize_embeddings=True,
        )[0].astype(np.float32)
        dense_scores = self.doc_embeddings @ q_emb

        q_tokens = strict_tokenize(query)
        bm25_scores = self._bm25_scores(q_tokens, num_docs)
        has_bm25_hit = bool(len(q_tokens) > 0 and float(np.max(bm25_scores)) > 0.0)

        used_bm25 = False
        if mode == "dense_only":
            final_scores = dense_scores
        elif mode == "bm25_only":
            final_scores = bm25_scores
            used_bm25 = has_bm25_hit
        else:
            apply_bm25 = has_bm25_hit
            if mode == "strict_gated" and apply_bm25:
                top_bm25 = float(np.max(bm25_scores))
                if top_bm25 < gate_bm25_min_score:
                    apply_bm25 = False
                elif num_docs >= 2:
                    top2_dense = np.partition(dense_scores, -2)[-2:]
                    dense_gap = float(np.max(top2_dense) - np.min(top2_dense))
                    if dense_gap >= gate_dense_margin:
                        apply_bm25 = False

            if apply_bm25:
                dense_ranks = self._rank_array(dense_scores)
                bm25_ranks = self._rank_array(bm25_scores)
                final_scores = (
                    dense_weight / (self.rrf_k + dense_ranks)
                    + bm25_weight / (self.rrf_k + bm25_ranks)
                )
                used_bm25 = True
            else:
                final_scores = dense_scores

        top_indices = np.argsort(-final_scores, kind="mergesort")[:k]
        return [
            {
                "index": int(idx),
                "document": self.documents[int(idx)],
                "score": float(final_scores[int(idx)]),
                "dense_score": float(dense_scores[int(idx)]),
                "bm25_score": float(bm25_scores[int(idx)]),
                "used_bm25": used_bm25,
            }
            for idx in top_indices
        ]
