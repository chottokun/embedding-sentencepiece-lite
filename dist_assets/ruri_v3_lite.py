"""lite 埋め込み推論ラッパーモジュール (ruri-v3 初出・モデル汎用版)
PyTorch / Transformers は完全不要。
依存パッケージ: sentencepiece_lite, onnxruntime / onnxruntime-gpu, numpy, huggingface_hub

モデル固有の情報 (特殊トークン ID・BOS/EOS 付与の有無・接頭辞・プーリング方式・
.spm.fb ファイル名・量子化モデル名) は、モデルディレクトリ内の lite_config.json から読み込む。
lite_config.json が存在しない場合は ruri-v3 の従来動作
(BOS=1 / EOS=2 / PAD=3、BOS+EOS 付与、Mean Pooling、CPU=FP32) にフォールバックするため、
既存の ruri-v3-*-lite リポジトリでもそのまま動作する。

ファイル解決はローカル優先: 明示指定の model_dir があればそのディレクトリのみ、
未指定ならローダー自身のディレクトリを探し、ローカルにあれば Hugging Face Hub の
API は一切呼ばない (HF_HUB_OFFLINE=1 でもそのまま動作する)。
ローカルに無いファイルだけを Hub から取得する。
"""
import ctypes
import json
import os
from typing import List, Optional, Tuple, Union
import numpy as np
import onnxruntime as ort
import sentencepiece_lite as spl
from huggingface_hub import hf_hub_download

# lite_config.json が無い場合のフォールバック (ruri-v3 の確定済み特殊トークン ID)
BOS_ID = 1   # <s>
EOS_ID = 2   # </s>
PAD_ID = 3   # <pad>

VALID_PRECISIONS = ("auto", "fp32", "fp16", "int8_wo_fp16", "int8_wo_fp32", "int8_full")

DEFAULT_CONFIG = {
    "bos_id": BOS_ID,
    "eos_id": EOS_ID,
    "pad_id": PAD_ID,
    "add_bos": True,
    "add_eos": True,
    "query_prefix": "検索クエリ: ",
    "passage_prefix": "文章: ",
    "pooling": "mean",
    "spm_fb": None,        # None の場合は従来の ruri_v3_<size>.spm.fb 命名規則で解決
    "embedding_dim": None,
    "gpu_precision": "fp16",   # "fp16" (CC>=7.0でFP16選択) | "fp32" (GPUでもFP32固定)
    "cpu_precision": "fp32",   # "int8_wo_fp16" | "int8_wo_fp32" | "int8_full" | "fp32"
    "allow_fp16": True,
    "fp16_cos_threshold": 0.995,
    "onnx_int8_wo_fp16": None,
    "onnx_int8_wo_fp32": None,
    "onnx_int8_full": None,
    "max_seq_length": 8192,
}

# モデルサイズ別の埋め込み次元数フォールバックマップ (ruri-v3 用)
MODEL_DIMS = {"30m": 256, "70m": 384, "130m": 512, "310m": 768}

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

def _local_search_dirs(model_dir: str = None) -> List[str]:
    """モデルファイルのローカル探索先: 明示指定があればそのディレクトリのみ、未指定ならローダー自身のディレクトリ"""
    if model_dir:
        return [model_dir]
    return [os.path.dirname(os.path.abspath(__file__))]


class RuriV3Lite:
    """lite 埋め込み軽量推論クラス (lite_config.json 駆動・モデル汎用)"""

    @staticmethod
    def _find_local(model_dir: str, filename: str) -> Union[str, None]:
        """ローカル探索先からファイルを探し、存在すればそのパスを返す (Hub は呼ばない)"""
        for d in _local_search_dirs(model_dir):
            candidate = os.path.join(d, filename)
            if os.path.isfile(candidate):
                return candidate
        return None

    @staticmethod
    def _resolve_model_path(repo_id: str, model_dir: str, filename: str) -> str:
        """モデルファイルパスを解決する (ローカル優先・ローカルに無ければ Hub から取得)"""
        local = RuriV3Lite._find_local(model_dir, filename)
        if local:
            return local
        return hf_hub_download(repo_id=repo_id, filename=filename)

    def _load_config(self, repo_id: str, model_dir: str) -> dict:
        """lite_config.json を読み込み、DEFAULT_CONFIG とマージして返す"""
        config = dict(DEFAULT_CONFIG)
        cfg_path = self._find_local(model_dir, "lite_config.json")
        if cfg_path is None and not (model_dir and os.path.exists(model_dir)):
            # 明示ディレクトリが指定されていない場合のみ Hub へ問い合わせる
            # (ruri 従来動作の維持)。失敗すれば既定値フォールバック。
            try:
                cfg_path = hf_hub_download(repo_id=repo_id, filename="lite_config.json")
            except Exception:
                cfg_path = None
        if cfg_path:
            with open(cfg_path, encoding="utf-8") as f:
                loaded = json.load(f)
            config.update({k: v for k, v in loaded.items() if v is not None})
            print(f"[RuriV3Lite] lite_config.json を読み込みました: {cfg_path}")
        return config

    def _filename_for_precision(self, prec: str) -> str:
        if prec == "fp32":
            return self.config.get("onnx") or "model.onnx"
        if prec == "fp16":
            return self.config.get("onnx_fp16") or "model_fp16.onnx"
        if prec == "int8_wo_fp16":
            return self.config.get("onnx_int8_wo_fp16") or "model_int8_wo_fp16.onnx"
        if prec == "int8_wo_fp32":
            return self.config.get("onnx_int8_wo_fp32") or "model_int8_wo_fp32.onnx"
        if prec == "int8_full":
            return self.config.get("onnx_int8_full") or "model_int8_full.onnx"
        raise ValueError(f"未対応の精度指定です: {prec} (候補: {VALID_PRECISIONS})")

    def _select_cpu_auto_precision(self) -> Tuple[str, str]:
        """CPU 実行時の自動精度選択 (lite_config.json の cpu_precision を尊重)"""
        cfg_cpu = str(self.config.get("cpu_precision", "fp32")).lower()
        if cfg_cpu == "int8_wo_fp16" and self.config.get("onnx_int8_wo_fp16"):
            return "int8_wo_fp16", self._filename_for_precision("int8_wo_fp16")
        if cfg_cpu == "int8_wo_fp32" and self.config.get("onnx_int8_wo_fp32"):
            return "int8_wo_fp32", self._filename_for_precision("int8_wo_fp32")
        if cfg_cpu == "int8_full" and self.config.get("onnx_int8_full"):
            return "int8_full", self._filename_for_precision("int8_full")
        return "fp32", self._filename_for_precision("fp32")

    def __init__(
        self,
        repo_id: str = "Chottokun/ruri-v3-30m-lite",
        model_dir: str = None,
        force_fp32: bool = False,
        force_fp16: bool = False,
        device: str = "auto",  # "auto", "cuda", "cpu"
        max_seq_length: Optional[int] = None,
        precision: str = "auto",  # "auto", "fp32", "fp16", "int8_wo_fp16", "int8_wo_fp32", "int8_full"
    ):
        """
        初期化:
        model_dir が指定されている場合はローカルパスから読み込み、
        未指定の場合はローダー自身のディレクトリ、次に Hugging Face Hub (repo_id) から取得します。
        precision は "auto" (既定: GPU=FP16 / CPU=lite_config.json の cpu_precision),
        "fp32", "fp16", "int8_wo_fp16", "int8_wo_fp32", "int8_full" から選択できます。
        """
        precision = (precision or "auto").lower()
        if precision not in VALID_PRECISIONS:
            raise ValueError(f"precision は {VALID_PRECISIONS} のいずれかを指定してください: {precision}")

        # 0. モデル固有設定 (特殊トークン・接頭辞・プーリング・精度ポリシー等) の読み込み
        self.config = self._load_config(repo_id, model_dir)
        self.bos_id = int(self.config["bos_id"])
        self.eos_id = int(self.config["eos_id"])
        self.pad_id = int(self.config["pad_id"])
        self.add_bos = bool(self.config["add_bos"])
        self.add_eos = bool(self.config["add_eos"])
        self.model_max_seq_length = int(self.config.get("max_seq_length", 8192))
        self.max_seq_length = self.model_max_seq_length
        if max_seq_length is not None:
            self.max_seq_length = self._resolve_max_length(max_seq_length)
        self.allow_fp16 = bool(self.config.get("allow_fp16", True)) and (
            self.config.get("gpu_precision", "fp16") == "fp16"
        )

        # 後方互換: force_fp32 / force_fp16 は precision="auto" より優先する
        explicit_precision: Optional[str] = None
        if force_fp32:
            explicit_precision = "fp32"
        elif force_fp16:
            explicit_precision = "fp16"
        elif precision != "auto":
            explicit_precision = precision

        available_providers = ort.get_available_providers()
        if explicit_precision in ("int8_wo_fp16", "int8_wo_fp32", "int8_full") and device == "auto":
            # 動的 INT8 は CPU 最適化形式のため、device="auto" では CPU を選択する
            want_cuda = False
        else:
            want_cuda = (device == "cuda") or (device == "auto" and "CUDAExecutionProvider" in available_providers)

        onnx_fp32_name = self._filename_for_precision("fp32")
        onnx_fp16_name = self._filename_for_precision("fp16")

        # 1. ハードウェア世代およびモデル別精度ポリシーに応じたモデル判定
        auto_cpu_quant = False
        if explicit_precision is not None:
            selected_precision = explicit_precision
            model_filename = self._filename_for_precision(selected_precision)
            print(f"[RuriV3Lite] 明示指定 precision={selected_precision} -> {model_filename} をロード")
        elif want_cuda and self.allow_fp16:
            capability = get_cuda_compute_capability()
            # Turing (7.5) / Ampere (8.6: RTX 3060) 以降は FP16
            # Pascal (6.1: GTX 1080) 等は 7.0 未満のため FP32
            if capability >= 7.0:
                selected_precision = "fp16"
                model_filename = onnx_fp16_name
                print(f"[RuriV3Lite] GPU Capability {capability:.1f} >= 7.0 検知 -> FP16 モデルをロード")
            else:
                selected_precision = "fp32"
                model_filename = onnx_fp32_name
                print(f"[RuriV3Lite] GPU Capability {capability:.1f} < 7.0 検知 (GTX 1080等) -> FP32 モデルをロード")
        elif want_cuda and not self.allow_fp16:
            selected_precision = "fp32"
            model_filename = onnx_fp32_name
            print("[RuriV3Lite] モデル精度ポリシー (gpu_precision=fp32) に従い FP32 モデルをロード")
        else:
            selected_precision, model_filename = self._select_cpu_auto_precision()
            auto_cpu_quant = selected_precision != "fp32"
            print(f"[RuriV3Lite] CPU 実行 (auto) -> {selected_precision} ({model_filename}) をロード")

        self.precision = selected_precision
        self.model_filename = model_filename

        # 2. モデル & トークナイザーの取得
        model_size = "30m"
        for s in ["310m", "130m", "70m", "30m"]:
            if s in repo_id.lower():
                model_size = s
                break

        fb_filename = self.config.get("spm_fb") or f"ruri_v3_{model_size}.spm.fb"

        try:
            model_path = self._resolve_model_path(repo_id, model_dir, model_filename)
        except Exception as e:
            if auto_cpu_quant:
                print(f"[RuriV3Lite] {model_filename} の取得に失敗 ({e}) -> FP32 ({onnx_fp32_name}) にフォールバック")
                self.precision = "fp32"
                self.model_filename = onnx_fp32_name
                model_path = self._resolve_model_path(repo_id, model_dir, onnx_fp32_name)
            else:
                raise

        fb_path = self._find_local(model_dir, fb_filename)
        if fb_path is None:
            for d in _local_search_dirs(model_dir):
                if os.path.isdir(d):
                    fbs = sorted(f for f in os.listdir(d) if f.endswith(".spm.fb"))
                    if fbs:
                        fb_path = os.path.join(d, fbs[0])
                        break
        if fb_path is None:
            try:
                fb_path = hf_hub_download(repo_id=repo_id, filename=fb_filename)
            except Exception:
                fb_path = hf_hub_download(repo_id=repo_id, filename="ruri_v3_30m.spm.fb")

        # 3. SentencePiece Lite トークナイザーの初期化 (FlatBuffers, SBP並列対応)
        self.tokenizer = spl.FastSBPTokenizer(fb_path)

        # 4. ONNX Runtime セッション初期化 (CUDA 失敗時は CPU 既定精度へフォールバック)
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        def _fallback_to_cpu_session():
            if explicit_precision is None:
                fb_prec, fb_file = self._select_cpu_auto_precision()
                if fb_file != self.model_filename:
                    try:
                        fb_path_resolved = self._resolve_model_path(repo_id, model_dir, fb_file)
                        self.precision = fb_prec
                        self.model_filename = fb_file
                        print(f"[RuriV3Lite] CPU 既定精度へ切替: {fb_prec} ({fb_file})")
                        return ort.InferenceSession(fb_path_resolved, sess_options, providers=["CPUExecutionProvider"])
                    except Exception:
                        pass
                if self.model_filename != onnx_fp32_name:
                    self.precision = "fp32"
                    self.model_filename = onnx_fp32_name
                    fb_path_resolved = self._resolve_model_path(repo_id, model_dir, onnx_fp32_name)
                    print(f"[RuriV3Lite] CPU FP32 へ切替: fp32 ({onnx_fp32_name})")
                    return ort.InferenceSession(fb_path_resolved, sess_options, providers=["CPUExecutionProvider"])
            return ort.InferenceSession(model_path, sess_options, providers=["CPUExecutionProvider"])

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
                # 実際に CUDA が選ばれたか確認 (サイレント CPU フォールバック対策)
                active_provider = self.session.get_providers()[0]
                if active_provider != "CUDAExecutionProvider":
                    print(
                        f"[RuriV3Lite] CUDAExecutionProvider が無効化され {active_provider} にフォールバックしました"
                    )
                    if explicit_precision is None:
                        fb_prec, fb_file = self._select_cpu_auto_precision()
                        if fb_file != self.model_filename or (
                            self.precision == "fp16" and self.model_filename != onnx_fp32_name
                        ):
                            self.session = _fallback_to_cpu_session()
                    print(
                        f"[RuriV3Lite] InferenceSession 初期化完了 "
                        f"(プロバイダ: {self.session.get_providers()[0]}, 精度: {self.precision})"
                    )
                else:
                    print(f"[RuriV3Lite] InferenceSession 初期化完了 (プロバイダ: {active_provider})")
            except Exception as e:
                print(f"[RuriV3Lite] CUDA 初期化失敗 ({e}) -> CPUExecutionProvider にフォールバックします")
                self.session = _fallback_to_cpu_session()
        else:
            self.session = ort.InferenceSession(model_path, sess_options, providers=["CPUExecutionProvider"])
            print("[RuriV3Lite] InferenceSession 初期化完了 (プロバイダ: CPUExecutionProvider)")

        # 出力テンソル形状から埋め込み次元数を取得 (動的軸等で非 int の場合は設定/マップからフォールバック)
        out_shape = self.session.get_outputs()[0].shape
        last_dim = out_shape[-1] if out_shape else None
        if isinstance(last_dim, int):
            self.embedding_dim = last_dim
        elif self.config.get("embedding_dim"):
            self.embedding_dim = int(self.config["embedding_dim"])
        else:
            self.embedding_dim = MODEL_DIMS.get(model_size, 256)

    def _resolve_max_length(self, max_length: Optional[int]) -> int:
        """max_length を検証し、モデル上限 (self.model_max_seq_length) 内に解決する。"""
        value = int(self.max_seq_length if max_length is None else max_length)
        if value <= 0:
            raise ValueError(f"max_length は正の整数を指定してください: {value}")
        if value > self.model_max_seq_length:
            print(
                f"[RuriV3Lite] 警告: max_length={value} がモデル上限 "
                f"({self.model_max_seq_length}) を超えているため {self.model_max_seq_length} に制限します"
            )
            return self.model_max_seq_length
        return value

    def encode(
        self,
        texts: Union[str, List[str]],
        max_length: Optional[int] = None,
        batch_size: int = 64,
        normalize_embeddings: bool = True
    ) -> np.ndarray:
        """
        テキストのリストを高次元埋め込みベクトルに変換します。

        Args:
            texts: 単一文字列または文字列のリスト
            max_length: 最大トークン長 (BOS/EOS含む。None の場合は self.max_seq_length、ruri-v3 既定は 8192)
            batch_size: バッチサイズ
            normalize_embeddings: True の場合 L2 正規化を実行 (コサイン類似度用)

        Returns:
            np.ndarray: shape (len(texts), self.embedding_dim) の埋め込みベクトル
        """
        if isinstance(texts, str):
            texts = [texts]

        if len(texts) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        pooling = self.config.get("pooling", "mean")
        if pooling != "mean":
            raise ValueError(f"未対応のプーリング方式です: {pooling}")

        effective_max_length = self._resolve_max_length(max_length)
        reserve = (1 if self.add_bos else 0) + (1 if self.add_eos else 0)

        # CPU 上で全件を sentencepiece_lite により高速トークナイズ
        tokenized = []
        for text in texts:
            tokens = self.tokenizer.encode(text)
            # BOS/EOS の付与は lite_config.json の設定に従う (モデル側定義が正)
            clipped_tokens = tokens[:max(0, effective_max_length - reserve)]
            ids = ([self.bos_id] if self.add_bos else []) + clipped_tokens + ([self.eos_id] if self.add_eos else [])
            tokenized.append(ids)

        # 長文・短文混在時の過剰パディングを防ぐため、バッチ数を超える場合は長さ降順にソート
        if len(tokenized) > batch_size:
            order = sorted(range(len(tokenized)), key=lambda idx: len(tokenized[idx]), reverse=True)
        else:
            order = list(range(len(tokenized)))

        result = np.empty((len(texts), self.embedding_dim), dtype=np.float32)

        for i in range(0, len(order), batch_size):
            batch_indices = order[i:i + batch_size]
            batch_ids = [tokenized[idx] for idx in batch_indices]

            seq_len = max(len(ids) for ids in batch_ids)
            # pad_id でパディング初期化
            input_ids = np.full((len(batch_ids), seq_len), fill_value=self.pad_id, dtype=np.int64)
            attention_mask = np.zeros((len(batch_ids), seq_len), dtype=np.int64)

            for b_idx, ids in enumerate(batch_ids):
                input_ids[b_idx, :len(ids)] = ids
                attention_mask[b_idx, :len(ids)] = 1

            # ONNX Runtime 推論
            outputs = self.session.run(None, {
                "input_ids": input_ids,
                "attention_mask": attention_mask
            })

            # Mean Pooling (attention_mask を考慮した加重平均)
            hidden_states = outputs[0].astype(np.float32)
            mask_expanded = attention_mask[:, :, np.newaxis].astype(np.float32)
            sum_embeddings = np.sum(hidden_states * mask_expanded, axis=1)
            sum_mask = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
            mean_pooled = sum_embeddings / sum_mask

            # L2 正規化
            if normalize_embeddings:
                norms = np.linalg.norm(mean_pooled, axis=1, keepdims=True)
                mean_pooled = mean_pooled / np.clip(norms, a_min=1e-12, a_max=None)

            result[batch_indices] = mean_pooled

        return result

    @staticmethod
    def _apply_prefix(texts: Union[str, List[str]], prefix: str) -> Union[str, List[str]]:
        if isinstance(texts, str):
            return prefix + texts
        return [prefix + t for t in texts]

    def encode_query(
        self,
        texts: Union[str, List[str]],
        **kwargs
    ) -> np.ndarray:
        """検索クエリ用: lite_config.json の query_prefix を付与して埋め込む"""
        return self.encode(self._apply_prefix(texts, self.config.get("query_prefix", "")), **kwargs)

    def encode_passages(
        self,
        texts: Union[str, List[str]],
        **kwargs
    ) -> np.ndarray:
        """検索対象文書用: lite_config.json の passage_prefix を付与して埋め込む"""
        return self.encode(self._apply_prefix(texts, self.config.get("passage_prefix", "")), **kwargs)

    # 文書側エイリアス
    encode_documents = encode_passages


# モデル汎用の別名 (ruri 以外の lite セットではこちらを使う)
LiteEmbedder = RuriV3Lite
