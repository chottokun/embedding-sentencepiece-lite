"""ruri-v3-reranker-310m 超軽量・高速リランカー推論ラッパーモジュール
PyTorch / Transformers は完全不要。
依存パッケージ: sentencepiece_lite, onnxruntime / onnxruntime-gpu, numpy, huggingface_hub
"""
import ctypes
import json
import os
import gzip
import shutil
from typing import List, Tuple, Dict, Any, Union, Optional
import numpy as np
import onnxruntime as ort
import sentencepiece_lite as spl
from huggingface_hub import hf_hub_download

# ruri-v3 (ModernBERT) の確定済み特殊トークン ID
BOS_ID = 1   # <s>
EOS_ID = 2   # </s>
PAD_ID = 3   # <pad>

DEFAULT_MAX_LENGTH = 2048
MAX_MODEL_LENGTH = 8192

DEFAULT_CONFIG = {
    "bos_id": BOS_ID,
    "eos_id": EOS_ID,
    "pad_id": PAD_ID,
    "default_max_length": DEFAULT_MAX_LENGTH,
    "max_seq_length": MAX_MODEL_LENGTH,
}


def _local_search_dirs(model_dir: Optional[str] = None) -> List[str]:
    """モデルファイルのローカル探索先: 明示指定があればそのディレクトリのみ、未指定ならローダー自身のディレクトリ"""
    if model_dir:
        return [model_dir]
    return [os.path.dirname(os.path.abspath(__file__))]

def get_cuda_compute_capability() -> float:
    """CUDA ドライバ経由で GPU の Compute Capability を取得 (PyTorch 完全不要)"""
    try:
        lib_names = ("nvcuda.dll",) if os.name == "nt" else ("libcuda.so.1", "libcuda.so")
        cuda = None
        for name in lib_names:
            try:
                cuda = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if cuda is None:
            return 0.0
        if cuda.cuInit(0) != 0:
            return 0.0
        device = ctypes.c_int()
        if cuda.cuDeviceGet(ctypes.byref(device), 0) != 0:
            return 0.0

        major = ctypes.c_int()
        minor = ctypes.c_int()
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
        # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
        cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, device)
        cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, device)
        return major.value + (minor.value / 10.0)
    except Exception:
        return 0.0

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """オーバーフロー耐性を持つ Sigmoid 関数"""
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x))
    )

class RuriV3RerankerLite:
    """ruri-v3-reranker-310m 超軽量リランカー推論クラス (Zero-Torch / lite_config.json 対応)"""

    @staticmethod
    def _find_local(model_dir: Optional[str], filename: str) -> Optional[str]:
        """ローカル探索先からファイルを探し、存在すればそのパスを返す (Hub は呼ばない)"""
        for d in _local_search_dirs(model_dir):
            candidate = os.path.join(d, filename)
            if os.path.isfile(candidate):
                return candidate
        return None

    def _load_config(self, repo_id: str, model_dir: Optional[str]) -> dict:
        """lite_config.json を読み込み、DEFAULT_CONFIG とマージして返す"""
        config = dict(DEFAULT_CONFIG)
        cfg_path = self._find_local(model_dir, "lite_config.json")
        if cfg_path is None and not (model_dir and os.path.exists(model_dir)):
            try:
                cfg_path = hf_hub_download(repo_id=repo_id, filename="lite_config.json")
            except Exception:
                cfg_path = None
        if cfg_path:
            with open(cfg_path, encoding="utf-8") as f:
                loaded = json.load(f)
            config.update({k: v for k, v in loaded.items() if v is not None})
            print(f"[RuriV3RerankerLite] lite_config.json を読み込みました: {cfg_path}")
        return config

    @staticmethod
    def _resolve_model_path(repo_id: str, model_dir: Optional[str], filename: str) -> str:
        """ローカルディレクトリまたは Hugging Face Hub からモデルファイルパスを解決する (Gzip 透過展開対応)"""
        if model_dir and os.path.exists(model_dir):
            model_path = os.path.join(model_dir, filename)
            # ローカルに .onnx がなく .onnx.gz がある場合は自動展開
            if not os.path.exists(model_path) and os.path.exists(model_path + ".gz"):
                print(f"[RuriV3RerankerLite] ローカルの {filename}.gz を自動展開中...")
                with gzip.open(model_path + ".gz", "rb") as f_in, open(model_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            return model_path

        # Hugging Face Hub からのダウンロード (Gzip 配信版があれば優先取得して透過解凍)
        gz_filename = filename + ".gz"
        try:
            gz_download_path = hf_hub_download(repo_id=repo_id, filename=gz_filename)
            target_onnx_path = os.path.splitext(gz_download_path)[0]
            if not os.path.exists(target_onnx_path) or os.path.getsize(target_onnx_path) == 0:
                print(f"[RuriV3RerankerLite] 透過的 Gzip 高速展開中 ({gz_filename} -> {filename})...")
                with gzip.open(gz_download_path, "rb") as f_in, open(target_onnx_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out)
            return target_onnx_path
        except Exception:
            # Gzip 版が存在しない場合は直接 .onnx をダウンロード
            return hf_hub_download(repo_id=repo_id, filename=filename)

    def __init__(
        self,
        repo_id: str = "Chottokun/ruri-v3-reranker-310m-lite",
        model_dir: Optional[str] = None,
        force_fp32: bool = False,
        precision: str = "auto",  # "auto", "fp32", "fp16", "int8", "int8_full"
        device: str = "auto",  # "auto", "cuda", "cpu"
        max_length: Optional[int] = None,
    ):
        """
        初期化:
        model_dir が指定されている場合はローカルパスから読み込み、
        未指定の場合は Hugging Face Hub (repo_id) からダウンロード・キャッシュします。

        Args:
            repo_id: Hugging Face リポジトリID
            model_dir: ローカルモデル保存ディレクトリ
            force_fp32: True の場合強制的に FP32 (互換性用引数)
            precision: モデル精度・サイズ指定
                - "auto": GPU (CC >= 7.0) では FP16、CPU では INT8-Full (301MB / 202MB Gzip)
                - "fp32": FP32 元モデル (約 1,200 MB, 最高精度)
                - "fp16": FP16 半精度 (約 601 MB, Tensor Core GPU 最適化)
                - "int8": INT8 線形層量子化 (約 526 MB, CPU高速)
                - "int8_full": INT8 線形層+語彙テーブル完全量子化 (約 301 MB / Gzip配信 202MB, 極小・高精度)
                - "pruned_16l": 16層剪定 INT8 モデル (約 220 MB / Gzip配信 178MB, 最速・超軽量)
            device: "auto", "cuda", "cpu"
            max_length: インスタンス既定の最大シーケンス長 (未指定時は lite_config.json の default_max_length または 2048、上限 max_seq_length=8192)
        """
        self.config = self._load_config(repo_id, model_dir)
        self.bos_id = int(self.config["bos_id"])
        self.eos_id = int(self.config["eos_id"])
        self.pad_id = int(self.config["pad_id"])
        self.model_max_length = int(self.config.get("max_seq_length", MAX_MODEL_LENGTH))
        config_default = min(
            int(self.config.get("default_max_length", DEFAULT_MAX_LENGTH)),
            self.model_max_length,
        )
        self.max_length = config_default
        if max_length is not None:
            self.max_length = self._resolve_max_length(max_length)

        available_providers = ort.get_available_providers()
        want_cuda = (device == "cuda") or (device == "auto" and "CUDAExecutionProvider" in available_providers)

        # 1. 精度・モデルファイル名の決定
        if precision == "pruned_16l":
            model_filename = "model_pruned_16l_int8.onnx"
            print("[RuriV3RerankerLite] precision='pruned_16l' 指定 -> 220MB (Gzip 178MB) 16層超軽量モデルをロード")
        elif precision == "int8_full":
            model_filename = "model_int8_full.onnx"
            print("[RuriV3RerankerLite] precision='int8_full' 指定 -> 301MB (Gzip 202MB) 極小量子化モデルをロード")
        elif precision == "int8":
            model_filename = "model_int8.onnx"
            print("[RuriV3RerankerLite] precision='int8' 指定 -> 526MB INT8 モデルをロード")
        elif precision == "fp16":
            model_filename = "model_fp16.onnx"
            print("[RuriV3RerankerLite] precision='fp16' 指定 -> 601MB FP16 モデルをロード")
        elif precision == "fp32" or force_fp32:
            model_filename = "model.onnx"
            print("[RuriV3RerankerLite] precision='fp32' 指定 -> 1,202MB FP32 モデルをロード")
        else:  # auto
            if want_cuda:
                capability = get_cuda_compute_capability()
                if capability >= 7.0:
                    model_filename = "model_fp16.onnx"
                    print(f"[RuriV3RerankerLite] GPU Capability {capability:.1f} >= 7.0 検知 -> FP16 モデルをロード")
                else:
                    model_filename = "model.onnx"
                    print(f"[RuriV3RerankerLite] GPU Capability {capability:.1f} < 7.0 検知 -> FP32 モデルをロード")
            else:
                model_filename = "model_int8_full.onnx"
                print("[RuriV3RerankerLite] CPU 実行 (precision='auto') -> 最適な 301MB (Gzip 202MB) INT8-Full モデルをロード")

        # 2. FlatBuffers トークナイザー辞書ファイル名の決定
        fb_filename = "ruri_v3_reranker_310m.spm.fb"

        model_path = self._resolve_model_path(repo_id, model_dir, model_filename)
        if model_dir and os.path.exists(model_dir):
            fb_path = os.path.join(model_dir, fb_filename)
            if not os.path.exists(fb_path):
                # 代替候補探索
                fbs = [f for f in os.listdir(model_dir) if f.endswith(".spm.fb")]
                if fbs:
                    fb_path = os.path.join(model_dir, fbs[0])
                else:
                    raise FileNotFoundError(f"FlatBuffers 辞書 (*.spm.fb) が {model_dir} に見つかりません。")
        else:
            try:
                fb_path = hf_hub_download(repo_id=repo_id, filename=fb_filename)
            except Exception:
                # 辞書は 310m と完全バイナリ一致のためフォールバック可能
                fb_path = hf_hub_download(repo_id=repo_id, filename="ruri_v3_310m.spm.fb")

        # 3. SentencePiece Lite トークナイザーの初期化 (FlatBuffers ゼロコピーロード)
        self.tokenizer = spl.FastSBPTokenizer(fb_path)

        # 4. ONNX Runtime セッション初期化
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if want_cuda:
            providers = [
                ("CUDAExecutionProvider", {
                    "device_id": 0,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "DEFAULT",
                    "do_copy_in_default_stream": True,
                }),
                "CPUExecutionProvider"
            ]
            try:
                self.session = ort.InferenceSession(model_path, sess_options, providers=providers)
                active_provider = self.session.get_providers()[0]
                print(f"[RuriV3RerankerLite] InferenceSession 初期化完了 (プロバイダ: {active_provider})")
            except Exception as e:
                print(f"[RuriV3RerankerLite] CUDA 初期化失敗 ({e}) -> CPUExecutionProvider にフォールバックします")
                if model_filename == "model_fp16.onnx":
                    if precision == "auto":
                        if model_dir and os.path.exists(model_dir):
                            int8_full_path = os.path.join(model_dir, "model_int8_full.onnx")
                            has_int8_full = os.path.exists(int8_full_path) or os.path.exists(int8_full_path + ".gz")
                            fallback_filename = "model_int8_full.onnx" if has_int8_full else "model.onnx"
                        else:
                            fallback_filename = "model_int8_full.onnx"
                    else:
                        fallback_filename = "model.onnx"
                    model_filename = fallback_filename
                    model_path = self._resolve_model_path(repo_id, model_dir, model_filename)
                self.session = ort.InferenceSession(model_path, sess_options, providers=["CPUExecutionProvider"])
        else:
            self.session = ort.InferenceSession(model_path, sess_options, providers=["CPUExecutionProvider"])
            print("[RuriV3RerankerLite] InferenceSession 初期化完了 (プロバイダ: CPUExecutionProvider)")

    def _resolve_max_length(self, max_length: Optional[int]) -> int:
        """max_length を検証し、モデル上限 (self.model_max_length) 内に解決する。"""
        value = int(self.max_length if max_length is None else max_length)
        if value <= 0:
            raise ValueError(f"max_length は正の整数を指定してください: {value}")
        if value > self.model_max_length:
            print(
                f"[RuriV3RerankerLite] 警告: max_length={value} がモデル上限 "
                f"({self.model_max_length}) を超えているため {self.model_max_length} に制限します"
            )
            return self.model_max_length
        return value

    def _tokenize_pair(self, query: str, document: str, max_length: int) -> List[int]:
        """
        クエリとドキュメントのペアを ModernBERT ペア形式にエンコードします。
        形式: [<s>, q_tokens..., </s>, <s>, doc_tokens..., </s>]
        
        トランケーション方針:
        質問の意味損失を防ぐため、クエリを優先的に保持し、超過分はドキュメントの後方を切り捨てます。
        """
        q_tokens = self.tokenizer.encode(query)
        d_tokens = self.tokenizer.encode(document)

        # 特殊トークン合計は 4 個: <s> q </s> <s> d </s>
        overhead = 4
        available_len = max(0, max_length - overhead)

        if len(q_tokens) + len(d_tokens) > available_len:
            # クエリが長すぎる場合はクエリも切り詰める (最大で available_len の半分まで)
            max_q_len = min(len(q_tokens), available_len // 2)
            if len(q_tokens) > max_q_len:
                q_tokens = q_tokens[:max_q_len]
            max_d_len = available_len - len(q_tokens)
            d_tokens = d_tokens[:max_d_len]

        return [self.bos_id] + q_tokens + [self.eos_id] + [self.bos_id] + d_tokens + [self.eos_id]

    def score(
        self,
        pairs: List[Tuple[str, str]],
        batch_size: int = 32,
        normalize: bool = True,
        max_length: Optional[int] = None,
    ) -> np.ndarray:
        """
        (query, document) ペアのリストに対してリランキングスコアを算出します。

        Args:
            pairs: (query, document) 文字列タプルのリスト
            batch_size: バッチサイズ
            normalize: True の場合、Sigmoid を適用して 0.0〜1.0 の確率スコアを返します。
                       False の場合、生の logits (未正規化スコア) を返します。
            max_length: 最大シーケンス長 (デフォルト: インスタンス設定値 [初期値 2048]、最大 8192 まで対応)

        Returns:
            np.ndarray: shape (len(pairs),) の 1次元浮動小数点配列
        """
        if not pairs:
            return np.empty((0,), dtype=np.float32)

        effective_max_length = self._resolve_max_length(max_length)

        # 1. CPU 上で全ペアを sentencepiece_lite により高速トークナイズ
        tokenized = [
            self._tokenize_pair(q, d, max_length=effective_max_length)
            for q, d in pairs
        ]

        # 長文・短文混在時の過剰パディングを防ぐため、バッチ数を超える場合は長さ降順にソート
        if len(tokenized) > batch_size:
            order = sorted(range(len(tokenized)), key=lambda idx: len(tokenized[idx]), reverse=True)
        else:
            order = list(range(len(tokenized)))

        result = np.empty((len(pairs),), dtype=np.float32)

        for i in range(0, len(order), batch_size):
            batch_indices = order[i:i + batch_size]
            batch_ids = [tokenized[idx] for idx in batch_indices]

            # 2. バッチ内動的パディング (無駄なパディングを排除して計算量削減)
            seq_len = max(len(ids) for ids in batch_ids)
            input_ids = np.full((len(batch_ids), seq_len), fill_value=self.pad_id, dtype=np.int64)
            attention_mask = np.zeros((len(batch_ids), seq_len), dtype=np.int64)

            for b_idx, ids in enumerate(batch_ids):
                input_ids[b_idx, :len(ids)] = ids
                attention_mask[b_idx, :len(ids)] = 1

            # 3. ONNX Runtime 推論実行
            outputs = self.session.run(None, {
                "input_ids": input_ids,
                "attention_mask": attention_mask
            })

            logits = outputs[0].reshape(-1).astype(np.float32)
            if normalize:
                batch_scores = _sigmoid(logits)
            else:
                batch_scores = logits

            result[batch_indices] = batch_scores

        return result

    def rerank(
        self,
        query: str,
        documents: List[str],
        batch_size: int = 32,
        top_k: Optional[int] = None,
        return_documents: bool = True,
        normalize: bool = True,
        max_length: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        クエリに対してドキュメント群をスコアリングし、スコア降順でリランキングした結果を返します。

        Args:
            query: 検索クエリ文字列
            documents: 候補ドキュメント文字列のリスト
            batch_size: バッチサイズ
            top_k: 返却する上位件数 (None の場合は全件)
            return_documents: 結果辞書に元のドキュメント文字列を含めるかどうか
            normalize: True の場合 Sigmoid 確率値 (0.0〜1.0)、False の場合 logits
            max_length: 最大シーケンス長 (デフォルト: インスタンス設定値 [初期値 2048]、最大 8192 まで対応)

        Returns:
            List[Dict[str, Any]]: 降順ソートされたリランキング結果リスト
            例:
            [
                {"index": 2, "score": 0.9852, "document": "..."},
                {"index": 0, "score": 0.4210, "document": "..."},
                ...
            ]
        """
        if not documents:
            return []

        pairs = [(query, doc) for doc in documents]
        scores = self.score(pairs, batch_size=batch_size, normalize=normalize, max_length=max_length)

        # スコア降順にインデックスをソート
        ranked_indices = np.argsort(scores)[::-1]

        if top_k is not None and top_k > 0:
            ranked_indices = ranked_indices[:top_k]

        results = []
        for idx in ranked_indices:
            item: Dict[str, Any] = {
                "index": int(idx),
                "score": float(scores[idx]),
            }
            if return_documents:
                item["document"] = documents[idx]
            results.append(item)

        return results
