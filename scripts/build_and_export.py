"""資産生成スクリプト (マルチモデル対応版)
ruri-v3 シリーズ (30m, 70m, 130m, 310m) に加え、SentencePiece 系の埋め込みモデル
(multilingual-e5-base, embeddinggemma-2) の lite 資産を生成する。

モデルごとの差異 (HF repo・トークナイザファイル・接頭辞・プーリング方式・
ライセンス・ONNX 書き出し対象) は MODEL_CONFIGS の設定表に集約する。
特殊トークン ID と BOS/EOS 付与の有無はハードコードせず、ビルド時に
AutoTokenizer と SentencePiece モデル自体から実測して lite_config.json に記録する。
書き出された ONNX は SentencePiece ネイティブの ID 空間で動作する
(HF 側の ID 空間と異なるモデルでは、埋め込み行列の行を置換して吸収する)。

ruri-v3 系では CPU 向け量子化モデルとして INT8_Wo_FP16 (attn.Wo / mlp.Wo を
動的 INT8 対象から除外し、除外重みを FP16 格納 + Cast(to=FLOAT) で圧縮) を生成し、
コサイン類似度ゲート付きで INT8_Full の可否も自動判定して lite_config.json に記録する。

使用例:
  uv run python scripts/build_and_export.py --model 70m
  uv run python scripts/build_and_export.py --model 70m --skip-int8
  uv run python scripts/build_and_export.py --model e5-base
  uv run python scripts/build_and_export.py --model gemma2 --out-root ~/lite_factory_outputs
  uv run python scripts/build_and_export.py --all
"""
import json
import os
import sys
import shutil
import argparse
import subprocess
import onnx
import torch
import sentencepiece as sp_lib
from onnxconverter_common import float16
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import hf_hub_download
from onnx_utils import (
    build_weight_name_map,
    cleanup_external_data,
    evaluate_onnx_cosine,
    find_ffn_intermediate_matmul_nodes,
    find_wo_matmul_nodes,
    quantize_dynamic_int8,
    sanitize_fp16_cast_nodes,
    verify_inline_onnx,
)

# INT8 量子化後のコサイン類似度検証に使う代表プローブ文 (14文: 日英・短長・数値/コード混在)
# role は "query" / "passage" / "raw" で、モデル別接頭辞 (cfg の query_prefix / passage_prefix) を付与する
QUANT_PROBE_ITEMS = [
    ("query", "日本の首都はどこですか？"),
    ("passage", "日本の首都は東京都であり、政治・経済・文化の中心地です。"),
    ("query", "What is the capital of France?"),
    ("passage", "Paris is the capital and most populous city of France."),
    ("query", "ONNX Runtime で CPU 推論を高速化する量子化手法について教えてください。"),
    ("passage", "動的 INT8 量子化では、重みを QInt8 に圧縮しつつ活性値を推論時に量子化します。出力射影層を除外して精度崩壊を防げる場合があります。"),
    ("passage", "自治体DX推進計画では、情報システムの標準化・共通化や行政手続きのオンライン化が進められています。一方で専門人材の不足や既存システムからの移行コストが課題として挙げられています。"),
    ("query", "Python asyncio gather exception handling"),
    ("passage", "def fetch_all(urls): return asyncio.gather(*[fetch(u) for u in urls], return_exceptions=True)"),
    ("query", "2025年Q4の売上高は前年比何%増ですか？"),
    ("passage", "2025年Q4の売上高は1,234,567千円（前年同期比+12.34%、営業利益率8.5%）でした。"),
    ("query", "短文"),
    ("passage", "OK."),
    ("raw", "The quick brown fox jumps over the lazy dog. Embedding models map natural language into dense vectors."),
]
# 後方互換 (テキストのみ参照される場合向け)
QUANT_PROBE_TEXTS = [t for _, t in QUANT_PROBE_ITEMS]


def _ruri_cfg(key: str) -> dict:
    return {
        "repo_id": f"cl-nagoya/ruri-v3-{key}",
        "family": "ruri-v3",
        "display_name": f"ruri-v3-{key}",
        "spm_filename": "tokenizer.model",
        "fb_filename": f"ruri_v3_{key}.spm.fb",
        "out_dirname": f"ruri_v3_{key}",
        # ruri-v3 公式の推奨接頭辞
        "query_prefix": "検索クエリ: ",
        "passage_prefix": "文章: ",
        "pooling": "mean",
        "license": "apache-2.0",
        "export_target": "auto",
        "gpu_precision": "fp16",
        "cpu_precision": "int8_wo_fp16",
        "allow_fp16": True,
        "fp16_cos_threshold": 0.995,
        # ModernBERT は融合 Wqkv を持つため形状フォールバックを許可 (名前正規化対策)
        "allow_wo_shape_fallback": True,
        "allow_int8_wo_fp16": True,
        "int8_wo_fp16_cos_threshold": 0.99,
        # ruri の既知実績 mean 0.996〜0.999 を壊さない範囲で単発劣化を検知する下限値
        "int8_wo_fp16_min_cos_threshold": 0.97,
        "allow_int8_wo_fp32": False,
        "int8_wo_fp32_cos_threshold": 0.99,
        "int8_wo_fp32_min_cos_threshold": 0.97,
        "allow_int8_full": True,
        "int8_full_cos_threshold": 0.97,
        "int8_full_min_cos_threshold": 0.92,
    }


MODEL_CONFIGS = {
    "30m": _ruri_cfg("30m"),
    "70m": _ruri_cfg("70m"),
    "130m": _ruri_cfg("130m"),
    "310m": _ruri_cfg("310m"),
    "e5-base": {
        "repo_id": "intfloat/multilingual-e5-base",
        "family": "multilingual-e5",
        "display_name": "multilingual-e5-base",
        "spm_filename": "sentencepiece.bpe.model",
        "fb_filename": "multilingual_e5_base.spm.fb",
        "out_dirname": "multilingual_e5_base",
        # E5 公式の推奨接頭辞 (モデルカード記載)
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "pooling": "mean",
        "license": "mit",
        "export_target": "auto",
        "gpu_precision": "fp16",
        # Stage3 診断・JMTEB 再評価 (JSTS 1457, JaQKet 50q/1550d):
        # Wo (24) のみ除外時は ΔR@10=-0.0400 / ΔNDCG@10=-0.0210 と未達だったが、
        # FFN intermediate.dense (12) を追加除外 (計36ノード, FP16格納) した C1 で
        # 327.2 MiB (FP32比 30.9%), mean_cos=0.995529 / min_cos=0.994074 (34文),
        # ΔSpearman=-0.004432 / ΔR@10=-0.020000 / ΔNDCG@10=+0.003801 と全基準 PASS。
        "cpu_precision": "int8_wo_fp16",
        "allow_fp16": True,
        "fp16_cos_threshold": 0.995,
        # XLM-R は q/k/v/out が全て [H, H] のため形状フォールバックは禁止 (重みハッシュ照合を使用)
        "allow_wo_shape_fallback": False,
        "exclude_ffn_intermediate": True,
        "allow_int8_wo_fp16": True,
        "int8_wo_fp16_cos_threshold": 0.99,
        "int8_wo_fp16_min_cos_threshold": 0.97,
        "allow_int8_wo_fp32": False,
        "int8_wo_fp32_cos_threshold": None,
        "int8_wo_fp32_min_cos_threshold": None,
        "allow_int8_full": False,
        "int8_full_cos_threshold": None,
        "int8_full_min_cos_threshold": None,
    },
    "gemma2": {
        "repo_id": "google/embeddinggemma-2",
        "family": "embeddinggemma",
        "display_name": "embeddinggemma-2",
        "spm_filename": "tokenizer.model",
        "fb_filename": "embeddinggemma_2.spm.fb",
        "out_dirname": "embeddinggemma_2",
        # config_sentence_transformers.json の prompts から検索用途を採用:
        #   "query" -> "task: search result | query: "
        #   "document" -> "title: none | text: " (タイトル無し文書)
        "query_prefix": "task: search result | query: ",
        "passage_prefix": "title: none | text: ",
        "pooling": "mean",
        "license": "apache-2.0",
        # マルチモーダル全体ではなくテキスト塔 (language_model) のみを書き出す。
        # テキスト入力に対する出力が全体モデルと完全一致することは検証済み。
        "export_target": "language_model",
        # Gemma 系は活性値のダイナミックレンジが広く、GPU (T4 等) の FP16 実行で
        # cos 0.870 まで劣化するため、既定の GPU 推論でも FP32 を強制する
        "gpu_precision": "fp32",
        # 実測 (14文プローブ, 真の Wo=48ノード除外 / FP32保持): 378.1 MiB (FP32比 -63.6%),
        # mean_cos=0.994678, min_cos=0.991243, CPU レイテンシ 1.23〜1.48x 高速化
        "cpu_precision": "int8_wo_fp32",
        "allow_fp16": False,
        "fp16_cos_threshold": None,
        "allow_wo_shape_fallback": False,
        "allow_int8_wo_fp16": False,
        "int8_wo_fp16_cos_threshold": None,
        "int8_wo_fp16_min_cos_threshold": None,
        "allow_int8_wo_fp32": True,
        "int8_wo_fp32_cos_threshold": 0.99,
        "int8_wo_fp32_min_cos_threshold": 0.97,
        "allow_int8_full": False,
        "int8_full_cos_threshold": None,
        "int8_full_min_cos_threshold": None,
    },
}

# 後方互換 (従来の SUPPORTED_MODELS 参照用)
SUPPORTED_MODELS = {k: v["repo_id"] for k, v in MODEL_CONFIGS.items()}

BASE_DIST_DIR = os.path.abspath("./dist_assets")
BUILD_DIR = os.path.abspath("./build_spm")
GLOBAL_WHEELS_DIR = os.path.join(BASE_DIST_DIR, "wheels")

os.makedirs(BASE_DIST_DIR, exist_ok=True)
os.makedirs(GLOBAL_WHEELS_DIR, exist_ok=True)
os.makedirs(BUILD_DIR, exist_ok=True)


def ensure_sentencepiece_tools_and_wheel():
    """sentencepiece_lite の C++ ツール (spm_to_fb) および Wheel をビルド (未作成時のみ)"""
    spm_repo_dir = os.path.join(BUILD_DIR, "sentencepiece")
    if not os.path.exists(spm_repo_dir):
        print("Cloning google/sentencepiece...")
        subprocess.run([
            "git", "clone", "--depth=1", "--recurse-submodules", "--shallow-submodules",
            "https://github.com/google/sentencepiece.git", spm_repo_dir
        ], check=True)

    spm_build_dir = os.path.join(spm_repo_dir, "build")
    spm_to_fb_bin = os.path.join(spm_build_dir, "lite", "spm_to_fb")
    if not os.path.exists(spm_to_fb_bin):
        print("Building sentencepiece and spm_to_fb with cmake...")
        subprocess.run([
            "cmake", "-B", spm_build_dir, "-S", spm_repo_dir,
            "-DSPM_ENABLE_SHARED=OFF", "-DSPM_BUILD_TEST=OFF", "-DCMAKE_BUILD_TYPE=Release"
        ], check=True)
        subprocess.run([
            "cmake", "--build", spm_build_dir, "--config", "Release", "-j", str(os.cpu_count() or 4)
        ], check=True)

    whl_files = [os.path.join(GLOBAL_WHEELS_DIR, f) for f in os.listdir(GLOBAL_WHEELS_DIR) if f.endswith(".whl")]
    if not whl_files:
        print("Building sentencepiece_lite Python wheel...")
        pkg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../packages/sentencepiece_lite"))
        if not os.path.exists(pkg_dir):
            pkg_dir = os.path.join(BUILD_DIR, "sentencepiece_lite_pkg")
        subprocess.run([
            sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", GLOBAL_WHEELS_DIR, pkg_dir
        ], check=True)
        whl_files = [os.path.join(GLOBAL_WHEELS_DIR, f) for f in os.listdir(GLOBAL_WHEELS_DIR) if f.endswith(".whl")]

    print(f"sentencepiece_lite wheel ready: {whl_files[0]}")
    print(f"spm_to_fb binary ready: {spm_to_fb_bin}")
    return spm_to_fb_bin, whl_files[0]


def _hf_id_of_piece(tokenizer, piece: str) -> int:
    return tokenizer.convert_tokens_to_ids([piece])[0]


def probe_special_tokens(tokenizer, sp, probe_text: str = "検証用テキストです。"):
    """AutoTokenizer の出力と SentencePiece の生 ID 列を突き合わせ、
    BOS/EOS 付与パターンと ID 空間 (同一 or HF 側オフセット) を実測する。

    Returns:
        dict: add_bos, add_eos, id_space ("sentencepiece" | "hf"),
              auto_ids, raw_ids
    """
    raw_ids = sp.Encode(probe_text)
    auto_ids = tokenizer(probe_text)["input_ids"]
    mapped_ids = [_hf_id_of_piece(tokenizer, sp.id_to_piece(i)) for i in raw_ids]

    def _structure(candidate_ids):
        add_bos = bool(
            tokenizer.bos_token_id is not None
            and auto_ids[:1] == [tokenizer.bos_token_id]
            and auto_ids[1:1 + len(candidate_ids)] == candidate_ids
        )
        rest = auto_ids[1:] if add_bos else auto_ids
        add_eos = bool(
            tokenizer.eos_token_id is not None
            and rest[-1:] == [tokenizer.eos_token_id]
            and rest[:len(candidate_ids)] == candidate_ids
        )
        core = rest[:len(candidate_ids)] if add_eos else rest
        return add_bos, add_eos, core == candidate_ids

    add_bos, add_eos, ok = _structure(raw_ids)
    if ok:
        return {"add_bos": add_bos, "add_eos": add_eos, "id_space": "sentencepiece",
                "auto_ids": auto_ids, "raw_ids": raw_ids}

    add_bos, add_eos, ok = _structure(mapped_ids)
    if ok:
        return {"add_bos": add_bos, "add_eos": add_eos, "id_space": "hf",
                "auto_ids": auto_ids, "raw_ids": raw_ids}

    raise RuntimeError(
        "トークナイザの ID 対応が想定外です。"
        f" auto={auto_ids} raw(sp)={raw_ids} mapped={mapped_ids}"
    )


def build_id_permutation(tokenizer, sp):
    """SentencePiece の piece id -> HF の token id への置換表を構築する。
    戻り値の perm[sp_id] が、その sp_id に対応する HF 側の埋め込み行番号。"""
    pieces = [sp.id_to_piece(i) for i in range(sp.GetPieceSize())]
    perm = tokenizer.convert_tokens_to_ids(pieces)
    if len(perm) != len(pieces):
        raise RuntimeError("convert_tokens_to_ids の戻り値長が語彙数と一致しません")
    unk_hf = tokenizer.unk_token_id
    suspicious = sum(
        1 for piece, hf_id in zip(pieces, perm)
        if hf_id == unk_hf and piece != tokenizer.unk_token
    )
    if suspicious:
        print(f"  [warn] HF 語彙に見つからず unk 扱いになった piece が {suspicious} 件あります")
    return perm


def apply_id_permutation(model, perm, pad_hf_id: int) -> int:
    """埋め込み行列の行を SentencePiece ネイティブ ID 空間に置換し、
    末尾に HF の pad 行を追加する。戻り値は新しい pad の ID (= 行数 - 1)。"""
    emb = model.get_input_embeddings()
    W = emb.weight.data
    index = torch.tensor(perm, dtype=torch.long)
    new_W = torch.cat([W[index], W[pad_hf_id:pad_hf_id + 1]], dim=0).clone()
    emb.weight = torch.nn.Parameter(new_W, requires_grad=False)
    if hasattr(emb, "num_embeddings"):
        emb.num_embeddings = new_W.shape[0]
    return new_W.shape[0] - 1


class _BackboneWrapper(torch.nn.Module):
    """(input_ids, attention_mask) -> last_hidden_state のみを返す薄いラッパー"""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state
        return out[0]


class _PermutedBackboneWrapper(torch.nn.Module):
    """ID 空間置換済みモデル用ラッパー

    XLM-R 系は position_ids を input_ids と padding_idx の比較から生成するため、
    埋め込み行列だけを SentencePiece ID 空間に置換すると、SP 空間で padding_idx と
    同じ値を持つトークン (例: e5 では <s>=1) が padding と誤認され、全トークンの
    position がずれる。そこで position_ids を「新しい pad id でマスクし、
    オフセットは HF 側 padding_idx」という元の意味論で明示的に計算して渡す。
    """

    def __init__(self, backbone, sp_pad_id: int, position_offset: int):
        super().__init__()
        self.backbone = backbone
        self.sp_pad_id = sp_pad_id
        self.position_offset = position_offset

    def forward(self, input_ids, attention_mask):
        mask = input_ids.ne(self.sp_pad_id).long()
        position_ids = torch.cumsum(mask, dim=1) * mask + self.position_offset
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state
        return out[0]


def _load_hf_model(repo_id: str):
    try:
        return AutoModel.from_pretrained(repo_id, dtype=torch.float32)
    except TypeError:
        return AutoModel.from_pretrained(repo_id, torch_dtype=torch.float32)


def _fetch_max_seq_length(repo_id: str, tokenizer=None, model=None):
    try:
        path = hf_hub_download(repo_id=repo_id, filename="sentence_bert_config.json")
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        val = cfg.get("max_seq_length")
        if isinstance(val, int) and val > 0:
            return val
    except Exception:
        pass
    if tokenizer is not None:
        tok_max = getattr(tokenizer, "model_max_length", None)
        if isinstance(tok_max, int) and 0 < tok_max < 1_000_000:
            return tok_max
    if model is not None:
        pos_max = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        if isinstance(pos_max, int) and pos_max > 0:
            return pos_max
    return None


def _encode_probe_batch(
    sp,
    bos_id,
    eos_id,
    add_bos: bool,
    add_eos: bool,
    query_prefix: str = "",
    passage_prefix: str = "",
):
    """モデル別接頭辞を付与して QUANT_PROBE_ITEMS を SentencePiece ID 列へ変換する。"""
    batch = []
    for role, text in QUANT_PROBE_ITEMS:
        if role == "query":
            full_text = query_prefix + text
        elif role == "passage":
            full_text = passage_prefix + text
        else:
            full_text = text
        ids = list(sp.Encode(full_text))
        if add_bos and bos_id is not None:
            ids = [int(bos_id)] + ids
        if add_eos and eos_id is not None:
            ids = ids + [int(eos_id)]
        batch.append(ids)
    return batch


def export_model(
    model_key: str,
    spm_to_fb_bin: str,
    wheel_path: str,
    out_root: str = None,
    skip_int8: bool = False,
    skip_int8_full: bool = False,
    int8_wo_fp16_threshold: float = None,
    int8_wo_fp16_min_threshold: float = None,
    int8_wo_fp32_threshold: float = None,
    int8_wo_fp32_min_threshold: float = None,
    int8_full_threshold: float = None,
    int8_full_min_threshold: float = None,
    keep_failed_int8_full: bool = False,
):
    cfg = MODEL_CONFIGS[model_key]
    repo_id = cfg["repo_id"]
    print(f"\n==================================================")
    print(f"  処理開始: {repo_id} ({model_key})")
    print(f"==================================================")

    base_out_dir = os.path.abspath(os.path.expanduser(out_root)) if out_root else BASE_DIST_DIR
    out_dir = os.path.join(base_out_dir, cfg["out_dirname"])
    os.makedirs(out_dir, exist_ok=True)
    wheels_sub_dir = os.path.join(out_dir, "wheels")
    os.makedirs(wheels_sub_dir, exist_ok=True)
    shutil.copyfile(wheel_path, os.path.join(wheels_sub_dir, os.path.basename(wheel_path)))

    # 1. トークナイザ辞書の取得と FlatBuffers (.spm.fb) 変換
    print(f"[{model_key}] 1/6: Tokenizer 辞書の取得と FlatBuffers 変換")
    dst_sp = os.path.join(out_dir, cfg["spm_filename"])
    if not os.path.exists(dst_sp):
        sp_path = hf_hub_download(repo_id=repo_id, filename=cfg["spm_filename"])
        shutil.copyfile(sp_path, dst_sp)
        os.chmod(dst_sp, 0o644)

    fb_path = os.path.join(out_dir, cfg["fb_filename"])
    if not os.path.exists(fb_path):
        print(f"Converting {dst_sp} -> {fb_path}...")
        subprocess.run([
            spm_to_fb_bin,
            f"--model={dst_sp}",
            f"--output={fb_path}"
        ], check=True)
    print(f"FlatBuffers: {fb_path} ({os.path.getsize(fb_path):,} bytes)")

    # 2. 特殊トークンの実測 (ハードコード禁止: モデル側定義から引く)
    print(f"[{model_key}] 2/6: 特殊トークンと ID 空間の実測")
    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    tokenizer.save_pretrained(out_dir)
    if model_key == "30m" and not out_root:
        tokenizer.save_pretrained(BASE_DIST_DIR)
    sp = sp_lib.SentencePieceProcessor()
    sp.Load(dst_sp)
    probe = probe_special_tokens(tokenizer, sp)
    print(f"  add_bos={probe['add_bos']} add_eos={probe['add_eos']} id_space={probe['id_space']}")
    print(f"  AutoTokenizer: bos={tokenizer.bos_token_id} eos={tokenizer.eos_token_id} "
          f"pad={tokenizer.pad_token_id} unk={tokenizer.unk_token_id}")
    print(f"  SentencePiece: bos={sp.bos_id()} eos={sp.eos_id()} pad={sp.pad_id()} unk={sp.unk_id()}")

    # 3. FP32 ONNX エクスポート
    print(f"[{model_key}] 3/6: FP32 ONNX エクスポート")
    model = _load_hf_model(repo_id)
    model.eval()

    permuted = False
    new_pad_id = None
    if probe["id_space"] == "hf":
        if tokenizer.pad_token_id is None:
            raise RuntimeError("ID 空間が HF 側なのに pad_token_id がありません")
        perm = build_id_permutation(tokenizer, sp)
        new_pad_id = apply_id_permutation(model, perm, tokenizer.pad_token_id)
        permuted = True
        print(f"  埋め込み行列を SentencePiece ID 空間に置換しました (pad_id={new_pad_id})")

    backbone = model
    if cfg["export_target"] == "language_model":
        backbone = model.language_model
        # テキスト塔のみの出力が全体モデルと一致することを確認してから書き出す
        enc = tokenizer(["検証用テキストです。"], return_tensors="pt")
        with torch.no_grad():
            full = model(**enc).last_hidden_state
            part = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            part = part.last_hidden_state if hasattr(part, "last_hidden_state") else part[0]
        max_diff = (full - part).abs().max().item()
        print(f"  テキスト塔の等価性チェック: max abs diff = {max_diff}")
        if max_diff > 1e-5:
            raise RuntimeError("テキスト塔の出力が全体モデルと一致しません")

    if permuted:
        position_offset = int(model.config.pad_token_id)
        wrapper = _PermutedBackboneWrapper(backbone, new_pad_id, position_offset)
        print(f"  position_ids 明示計算ラッパーを使用 (pad={new_pad_id}, offset={position_offset})")
    else:
        wrapper = _BackboneWrapper(backbone)

    # ダミー入力は lite 側の実運用形式 (SentencePiece 生 ID + 実測した BOS/EOS) で作る
    dummy_raw = sp.Encode("テストテキストです。")
    dummy_ids = list(dummy_raw)
    if probe["add_bos"]:
        dummy_ids = [sp.bos_id()] + dummy_ids
    if probe["add_eos"]:
        dummy_ids = dummy_ids + [sp.eos_id()]
    dummy_inputs = {
        "input_ids": torch.tensor([dummy_ids], dtype=torch.long),
        "attention_mask": torch.ones((1, len(dummy_ids)), dtype=torch.long),
    }
    with torch.no_grad():
        embedding_dim = int(wrapper(dummy_inputs["input_ids"], dummy_inputs["attention_mask"]).shape[-1])
    print(f"  埋め込み次元数: {embedding_dim}")

    fp32_onnx_path = os.path.join(out_dir, "model.onnx")
    cleanup_external_data(fp32_onnx_path)

    torch.onnx.export(
        wrapper,
        (dummy_inputs["input_ids"], dummy_inputs["attention_mask"]),
        fp32_onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
        },
        opset_version=17,
        do_constant_folding=True,
        external_data=False,
    )

    # PyTorch 2.14 Split 属性サニタイズ (単一 ONNX ファイルとして保存し外部データ参照を禁止)
    fp32_model = onnx.load(fp32_onnx_path)
    for node in fp32_model.graph.node:
        if node.op_type == "Split":
            attrs_to_remove = [a for a in node.attribute if a.name == "num_outputs"]
            for a in attrs_to_remove:
                node.attribute.remove(a)
    onnx.save(fp32_model, fp32_onnx_path, save_as_external_data=False)
    verify_inline_onnx(fp32_onnx_path)
    print(f"FP32 ONNX ready: {fp32_onnx_path} ({os.path.getsize(fp32_onnx_path) / (1024 * 1024):.1f} MiB)")

    # 4. FP16 変換
    print(f"[{model_key}] 4/6: FP16 ONNX 変換")
    fp16_model = float16.convert_float_to_float16(
        fp32_model,
        keep_io_types=True,
        disable_shape_infer=False
    )
    fixed_casts = sanitize_fp16_cast_nodes(fp16_model)
    if fixed_casts:
        print(f"  FP16 Cast ノード属性を {fixed_casts} 件補正しました")
    fp16_onnx_path = os.path.join(out_dir, "model_fp16.onnx")
    cleanup_external_data(fp16_onnx_path)
    onnx.save(fp16_model, fp16_onnx_path, save_as_external_data=False)
    verify_inline_onnx(fp16_onnx_path)
    print(f"FP16 ONNX ready: {fp16_onnx_path} ({os.path.getsize(fp16_onnx_path) / (1024 * 1024):.1f} MiB)")

    if permuted:
        lite_bos_id, lite_eos_id, lite_unk_id = sp.bos_id(), sp.eos_id(), sp.unk_id()
        lite_pad_id = new_pad_id
    else:
        lite_bos_id = tokenizer.bos_token_id
        lite_eos_id = tokenizer.eos_token_id
        lite_unk_id = tokenizer.unk_token_id
        lite_pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else sp.pad_id()

    # 5. CPU 向け INT8 量子化 (INT8_Wo_FP16 / INT8_Wo_FP32 およびゲート付き INT8_Full)
    print(f"[{model_key}] 5/6: CPU 向け INT8 量子化とコサイン類似度検証")
    quant_metadata = {}
    onnx_int8_wo_fp16_name = None
    onnx_int8_wo_fp32_name = None
    onnx_int8_full_name = None
    resolved_cpu_precision = "fp32"

    do_int8_wo_fp16 = (not skip_int8) and bool(cfg.get("allow_int8_wo_fp16", False))
    do_int8_wo_fp32 = (not skip_int8) and bool(cfg.get("allow_int8_wo_fp32", False))
    do_int8_full = (not skip_int8) and (not skip_int8_full) and bool(cfg.get("allow_int8_full", False))

    if do_int8_wo_fp16 or do_int8_wo_fp32 or do_int8_full:
        probe_batch = _encode_probe_batch(
            sp,
            lite_bos_id,
            lite_eos_id,
            probe["add_bos"],
            probe["add_eos"],
            query_prefix=cfg.get("query_prefix", ""),
            passage_prefix=cfg.get("passage_prefix", ""),
        )
        _cfg_obj = getattr(backbone, "config", None)
        num_layers = (
            getattr(_cfg_obj, "num_hidden_layers", None)
            or getattr(_cfg_obj, "num_layers", None)
            or getattr(_cfg_obj, "n_layers", None)
        )
        allow_shape_fb = bool(cfg.get("allow_wo_shape_fallback", False))

        wo_nodes = []
        inter_nodes = []
        weight_map = None
        if do_int8_wo_fp16 or do_int8_wo_fp32:
            # 1) まず生のノード/initializer 名で検出する
            raw_wo_nodes = find_wo_matmul_nodes(
                fp32_model,
                hidden_size=embedding_dim,
                allow_shape_fallback=False,
                expected_num_layers=num_layers,
                strict_count_check=False,
            )
            raw_ok = bool(raw_wo_nodes)
            if raw_ok and num_layers is not None:
                expected_cnt = int(num_layers) * 2
                raw_ok = len(raw_wo_nodes) == expected_cnt
                if not raw_ok:
                    print(
                        f"  [info] 名前ベースの Wo 検出が件数不一致 "
                        f"(検出={len(raw_wo_nodes)}, 期待={expected_cnt}) のため、"
                        "重みハッシュ照合でパラメータ名を復元します"
                    )
            if raw_ok:
                wo_nodes = raw_wo_nodes
            else:
                if not raw_wo_nodes:
                    print("  [info] 名前ベースの Wo 検出が 0 件のため、重みハッシュ照合でパラメータ名を復元します")
                weight_map = build_weight_name_map(backbone, fp32_model)
                wo_nodes = find_wo_matmul_nodes(
                    fp32_model,
                    hidden_size=embedding_dim,
                    allow_shape_fallback=allow_shape_fb,
                    weight_name_map=weight_map,
                    expected_num_layers=num_layers,
                    strict_count_check=True,
                )

            if wo_nodes and bool(cfg.get("exclude_ffn_intermediate", False)):
                inter_nodes = find_ffn_intermediate_matmul_nodes(fp32_model)
                if not inter_nodes or (num_layers is not None and len(inter_nodes) != int(num_layers)):
                    if weight_map is None:
                        weight_map = build_weight_name_map(backbone, fp32_model)
                    inter_nodes = find_ffn_intermediate_matmul_nodes(
                        fp32_model, weight_name_map=weight_map
                    )
                if num_layers is not None and len(inter_nodes) != int(num_layers):
                    print(
                        f"  [warn] FFN intermediate 除外ノード数の不一致を検知: "
                        f"検出={len(inter_nodes)}, 期待={num_layers}。Wo のみ除外で続行します。"
                    )
                    inter_nodes = []
                else:
                    print(f"  [info] FFN intermediate 層も除外対象に追加: {len(inter_nodes)} ノード")

        exclude_nodes = sorted(set(wo_nodes) | set(inter_nodes))

        for variant_key, enabled, compress_fp16, out_filename, mean_override, min_override, cfg_mean_key, cfg_min_key in (
            (
                "int8_wo_fp16",
                do_int8_wo_fp16,
                True,
                "model_int8_wo_fp16.onnx",
                int8_wo_fp16_threshold,
                int8_wo_fp16_min_threshold,
                "int8_wo_fp16_cos_threshold",
                "int8_wo_fp16_min_cos_threshold",
            ),
            (
                "int8_wo_fp32",
                do_int8_wo_fp32,
                False,
                "model_int8_wo_fp32.onnx",
                int8_wo_fp32_threshold,
                int8_wo_fp32_min_threshold,
                "int8_wo_fp32_cos_threshold",
                "int8_wo_fp32_min_cos_threshold",
            ),
        ):
            if not enabled:
                continue
            label = variant_key.upper()
            if not exclude_nodes:
                print(f"  [info] 有効な Wo MatMul ノード集合が得られないため {label} をスキップします")
                continue
            wo_thresh = mean_override if mean_override is not None else float(cfg.get(cfg_mean_key) or 0.99)
            wo_min_thresh = min_override if min_override is not None else cfg.get(cfg_min_key)
            variant_path = os.path.join(out_dir, out_filename)
            stats = quantize_dynamic_int8(
                fp32_onnx_path,
                variant_path,
                nodes_to_exclude=exclude_nodes,
                compress_excluded_to_fp16=compress_fp16,
            )
            mean_cos, min_cos = evaluate_onnx_cosine(
                fp32_onnx_path, variant_path, probe_batch, int(lite_pad_id), pooling=cfg.get("pooling", "mean")
            )
            size_mib = round(stats["size_bytes"] / (1024 * 1024), 2)
            passed = (mean_cos >= wo_thresh) and (
                wo_min_thresh is None or min_cos >= float(wo_min_thresh)
            )
            quant_metadata[variant_key] = {
                "file": out_filename if passed else None,
                "size_mib": size_mib,
                "mean_cos": round(mean_cos, 6),
                "min_cos": round(min_cos, 6),
                "threshold": wo_thresh,
                "min_threshold": float(wo_min_thresh) if wo_min_thresh is not None else None,
                "wo_nodes_excluded": len(exclude_nodes),
                "ffn_intermediate_excluded": bool(inter_nodes),
                "wo_tensors_fp16": stats["fp16_compressed_tensors"],
                "status": "passed" if passed else "rejected_below_threshold",
            }
            if passed:
                if variant_key == "int8_wo_fp16":
                    onnx_int8_wo_fp16_name = out_filename
                else:
                    onnx_int8_wo_fp32_name = out_filename
                if cfg.get("cpu_precision") == variant_key:
                    resolved_cpu_precision = variant_key
                print(
                    f"  {label} PASS: {size_mib:.1f} MiB | "
                    f"mean_cos={mean_cos:.6f} min_cos={min_cos:.6f} "
                    f"(除外={len(exclude_nodes)}, FP16化={stats['fp16_compressed_tensors']})"
                )
            else:
                os.remove(variant_path)
                print(
                    f"  {label} REJECTED: mean_cos={mean_cos:.6f} (閾値>={wo_thresh}), "
                    f"min_cos={min_cos:.6f} (下限>={wo_min_thresh}) のため削除しました (CPU 既定は fp32 を維持)"
                )

        if do_int8_full:
            full_thresh = (
                int8_full_threshold
                if int8_full_threshold is not None
                else float(cfg.get("int8_full_cos_threshold") or 0.97)
            )
            full_min_thresh = (
                int8_full_min_threshold
                if int8_full_min_threshold is not None
                else cfg.get("int8_full_min_cos_threshold")
            )
            int8_full_path = os.path.join(out_dir, "model_int8_full.onnx")
            stats_full = quantize_dynamic_int8(
                fp32_onnx_path,
                int8_full_path,
                nodes_to_exclude=None,
                compress_excluded_to_fp16=False,
            )
            mean_cos, min_cos = evaluate_onnx_cosine(
                fp32_onnx_path, int8_full_path, probe_batch, int(lite_pad_id), pooling=cfg.get("pooling", "mean")
            )
            size_mib = round(stats_full["size_bytes"] / (1024 * 1024), 2)
            passed = (mean_cos >= full_thresh) and (
                full_min_thresh is None or min_cos >= float(full_min_thresh)
            )
            keep_file = passed or keep_failed_int8_full
            quant_metadata["int8_full"] = {
                "file": "model_int8_full.onnx" if keep_file else None,
                "size_mib": size_mib,
                "mean_cos": round(mean_cos, 6),
                "min_cos": round(min_cos, 6),
                "threshold": full_thresh,
                "min_threshold": float(full_min_thresh) if full_min_thresh is not None else None,
                "status": "passed" if passed else "rejected_below_threshold",
            }
            if passed:
                onnx_int8_full_name = "model_int8_full.onnx"
                print(
                    f"  INT8_Full PASS: {size_mib:.1f} MiB | "
                    f"mean_cos={mean_cos:.6f} min_cos={min_cos:.6f} (閾値 >= {full_thresh})"
                )
            else:
                if keep_failed_int8_full:
                    onnx_int8_full_name = "model_int8_full.onnx"
                    print(
                        f"  INT8_Full WARN: mean_cos={mean_cos:.6f} < {full_thresh} "
                        f"(--keep-failed-int8-full 指定により保持)"
                    )
                else:
                    os.remove(int8_full_path)
                    print(
                        f"  INT8_Full REJECTED: mean_cos={mean_cos:.6f} (閾値>={full_thresh}), "
                        f"min_cos={min_cos:.6f} (下限>={full_min_thresh}) "
                        f"(精度崩壊を検知したため model_int8_full.onnx を除外)"
                    )
    else:
        print("  INT8 量子化はスキップされました")

    # 6. lite_config.json・ラッパー・README の配置
    print(f"[{model_key}] 6/6: lite_config.json・ラッパーおよび README の配置")
    eff_int8_wo_fp16_th = (
        int8_wo_fp16_threshold
        if int8_wo_fp16_threshold is not None
        else cfg.get("int8_wo_fp16_cos_threshold")
    )
    eff_int8_wo_fp16_min_th = (
        int8_wo_fp16_min_threshold
        if int8_wo_fp16_min_threshold is not None
        else cfg.get("int8_wo_fp16_min_cos_threshold")
    )
    eff_int8_wo_fp32_th = (
        int8_wo_fp32_threshold
        if int8_wo_fp32_threshold is not None
        else cfg.get("int8_wo_fp32_cos_threshold")
    )
    eff_int8_wo_fp32_min_th = (
        int8_wo_fp32_min_threshold
        if int8_wo_fp32_min_threshold is not None
        else cfg.get("int8_wo_fp32_min_cos_threshold")
    )
    eff_int8_full_th = (
        int8_full_threshold
        if int8_full_threshold is not None
        else cfg.get("int8_full_cos_threshold")
    )
    eff_int8_full_min_th = (
        int8_full_min_threshold
        if int8_full_min_threshold is not None
        else cfg.get("int8_full_min_cos_threshold")
    )

    lite_config = {
        "model_key": model_key,
        "base_model": repo_id,
        "family": cfg["family"],
        "spm_fb": cfg["fb_filename"],
        "onnx": "model.onnx",
        "onnx_fp16": "model_fp16.onnx",
        "onnx_int8_wo_fp16": onnx_int8_wo_fp16_name,
        "onnx_int8_wo_fp32": onnx_int8_wo_fp32_name,
        "onnx_int8_full": onnx_int8_full_name,
        "bos_id": lite_bos_id,
        "eos_id": lite_eos_id,
        "pad_id": lite_pad_id,
        "unk_id": lite_unk_id,
        "add_bos": probe["add_bos"],
        "add_eos": probe["add_eos"],
        "query_prefix": cfg["query_prefix"],
        "passage_prefix": cfg["passage_prefix"],
        "pooling": cfg["pooling"],
        "embedding_dim": embedding_dim,
        "license": cfg["license"],
        "token_id_space": "sentencepiece",
        "gpu_precision": cfg.get("gpu_precision", "fp16"),
        "cpu_precision": resolved_cpu_precision,
        "allow_fp16": cfg.get("allow_fp16", True),
        "fp16_cos_threshold": cfg.get("fp16_cos_threshold", 0.995),
        "int8_wo_fp16_cos_threshold": eff_int8_wo_fp16_th,
        "int8_wo_fp16_min_cos_threshold": eff_int8_wo_fp16_min_th,
        "int8_wo_fp32_cos_threshold": eff_int8_wo_fp32_th,
        "int8_wo_fp32_min_cos_threshold": eff_int8_wo_fp32_min_th,
        "int8_full_cos_threshold": eff_int8_full_th,
        "int8_full_min_cos_threshold": eff_int8_full_min_th,
    }
    if quant_metadata:
        lite_config["quantization"] = quant_metadata
    max_seq_length = _fetch_max_seq_length(repo_id, tokenizer=tokenizer, model=model)
    if max_seq_length:
        lite_config["max_seq_length"] = max_seq_length
    if permuted:
        lite_config["id_space_note"] = (
            "HF 側 ID 空間と異なるため、埋め込み行列の行を SentencePiece "
            "ネイティブ ID 空間に置換し、末尾に pad 専用行を追加済み。position_ids は新しい pad id で明示計算するよう調整済み"
        )
    with open(os.path.join(out_dir, "lite_config.json"), "w", encoding="utf-8") as f:
        json.dump(lite_config, f, ensure_ascii=False, indent=2)
    print(
        f"  lite_config.json: bos={lite_bos_id} eos={lite_eos_id} pad={lite_pad_id} unk={lite_unk_id} "
        f"cpu_precision={resolved_cpu_precision}"
    )

    loader_src = os.path.join(BASE_DIST_DIR, "ruri_v3_lite.py")
    hybrid_src = os.path.join(BASE_DIST_DIR, "ruri_v3_hybrid_lite.py")
    if cfg["family"] == "ruri-v3":
        shutil.copyfile(loader_src, os.path.join(out_dir, "ruri_v3_lite.py"))
        if os.path.exists(hybrid_src):
            shutil.copyfile(hybrid_src, os.path.join(out_dir, "ruri_v3_hybrid_lite.py"))
        readme_content = build_ruri_readme(model_key, cfg, wheel_path, lite_config)
        # LICENSE ファイルの配置
        shutil.copyfile("LICENSE", os.path.join(out_dir, "LICENSE"))
    else:
        shutil.copyfile(loader_src, os.path.join(out_dir, "lite_embed.py"))
        readme_content = build_generic_readme(model_key, cfg, wheel_path, lite_config, permuted)
        write_license_file(cfg, out_dir)

    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_content)

    print(f"完了: {repo_id} ({model_key}) の資産生成が完了しました: {out_dir}")


def build_ruri_readme(model_key: str, cfg: dict, wheel_path: str, lite_config: dict = None) -> str:
    repo_id = cfg["repo_id"]
    lite_config = lite_config or {}
    has_int8_wo = bool(lite_config.get("onnx_int8_wo_fp16"))
    quant_section = ""
    if has_int8_wo:
        qinfo = (lite_config.get("quantization") or {}).get("int8_wo_fp16") or {}
        size_note = f" ({qinfo['size_mib']:.1f} MiB, mean_cos={qinfo['mean_cos']:.5f})" if "size_mib" in qinfo else ""
        quant_section = f"""
## 精度モードの選択 (CPU / GPU)

- GPU (CUDA CC >= 7.0): 既定で `model_fp16.onnx` を使用します。
- CPU: 既定で `model_int8_wo_fp16.onnx`{size_note} を使用します (`attn.Wo` / `mlp.Wo` を INT8 量子化から除外して FP16 格納することで精度崩壊を防止)。
- 明示指定する場合は `precision="fp32" | "fp16" | "int8_wo_fp16" | "int8_full"` を渡してください。

```python
# CPU 向け推奨 (INT8_Wo_FP16)
model = RuriV3Lite(repo_id="Chottokun/ruri-v3-{model_key}-lite", device="cpu", precision="int8_wo_fp16")

# 任意: bm25s を組み合わせたハイブリッド検索 (uv pip install bm25s)
from ruri_v3_hybrid_lite import RuriV3HybridLite

hybrid = RuriV3HybridLite(embedder=model)
hybrid.index(["日本の首都は東京都です。", "大阪は関西地方の主要都市です。"])
hits = hybrid.search("日本の首都はどこですか？", top_k=2, mode="strict_w80")
```
"""

    return f"""---
license: apache-2.0
language:
- ja
base_model: {repo_id}
pipeline_tag: feature-extraction
tags:
- sentence-similarity
- embeddings
- sentencepiece_lite
- onnx
- zero-torch
---

# ruri-v3-{model_key}-lite: Zero-Torch & Ultra-Fast Japanese Embeddings

[`{repo_id}`](https://huggingface.co/{repo_id}) を、**PyTorch / Transformers 一切不要（Zero-Torch）** かつ **C++ コンパイル不要（事前ビルドWheel配布）** で実行できるように最適化した軽量日本語埋め込み環境です。

## インストール手順

```bash
uv pip install https://huggingface.co/Chottokun/ruri-v3-{model_key}-lite/resolve/main/wheels/{os.path.basename(wheel_path)} onnxruntime numpy huggingface_hub
```

## クイックスタート

```python
from ruri_v3_lite import RuriV3Lite
import numpy as np

# インスタンス化 (GPU は FP16、CPU は INT8_Wo_FP16 を自動選択)
model = RuriV3Lite(repo_id="Chottokun/ruri-v3-{model_key}-lite")

queries = ["検索クエリ: 日本の首都はどこですか？"]
documents = [
    "文章: 日本の首都は東京都です。",
    "文章: 大阪は関西地方の主要都市です。"
]

q_emb = model.encode(queries)
d_emb = model.encode(documents)

similarities = np.dot(q_emb, d_emb.T)[0]
print(f"クエリ vs 東京: {{similarities[0]:.4f}}")
print(f"クエリ vs 大阪: {{similarities[1]:.4f}}")
```
{quant_section}
---

## License & Redistribution Terms (Apache License, Version 2.0)

This model repository, converted binaries, and wrapper scripts are distributed under the **Apache License, Version 2.0** (the "License"). You may not use these files except in compliance with the License. You may obtain a copy of the License at:

[http://www.apache.org/licenses/LICENSE-2.0](http://www.apache.org/licenses/LICENSE-2.0)

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.

### Upstream Components & Notices of Modification (Section 4)

1. **Base Embedding Model**:
   - **Model**: [{repo_id}](https://huggingface.co/{repo_id})
   - **Copyright**: Copyright 2024 Hayato Tsukagoshi and Ryohei Sasano (Nagoya University NLP Laboratory)
   - **License**: [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0)
   - **Prominent Notice of Modification (Section 4b)**:
     - Converted original PyTorch Safetensors weights into ONNX (FP32, FP16, and INT8_Wo_FP16) formats.
     - Converted official SentencePiece model into FlatBuffers serialization format (`.spm.fb`).
     - Added independent inference implementation (`ruri_v3_lite.py`) and optional BM25 hybrid wrapper (`ruri_v3_hybrid_lite.py`) decoupling from PyTorch and Transformers.

2. **Tokenizer Engine**:
   - **Library**: [Google SentencePiece Lite](https://google.github.io/sentencepiece/lite/)
   - **Repository**: [github.com/google/sentencepiece](https://github.com/google/sentencepiece)
   - **Copyright**: Copyright 2018 Google LLC
   - **License**: [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0)
   - **Prominent Notice of Modification (Section 4b)**:
     - Built and packaged as a standalone C++20 Python wheel with Safe Boundary Pre-tokenization (SBP) support.

### Citations

#### Ruri (Embedding Model)
```bibtex
@misc{{Ruri,
  title={{Ruri: Japanese General Text Embeddings}}, 
  author={{Hayato Tsukagoshi and Ryohei Sasano}},
  year={{2024}},
  eprint={{2409.07737}},
  archivePrefix={{arXiv}},
  primaryClass={{cs.CL}},
  url={{https://arxiv.org/abs/2409.07737}}, 
}}
```

#### SentencePiece (Tokenizer)
```bibtex
@inproceedings{{kudo-richardson-2018-sentencepiece,
  title = "{{S}}entence{{P}}iece: A simple and language independent subword tokenizer and detokenizer for {{N}}eural {{T}}ext {{P}}rocessing",
  author = "Kudo, Taku and Richardson, John",
  booktitle = "Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations",
  month = nov,
  year = "2018",
  address = "Brussels, Belgium",
  publisher = "Association for Computational Linguistics",
  url = "https://aclanthology.org/D18-2012",
  doi = "10.18653/v1/D18-2012",
  pages = "66--71",
}}
```

---

## License File
A full copy of the license is included in [LICENSE](LICENSE).
"""


# モデルごとの上流クレジット情報 (汎用 README / LICENSE 生成用)
UPSTREAM_CREDITS = {
    "multilingual-e5": {
        "copyright": "Copyright (c) Microsoft Corporation",
        "license_url": "https://opensource.org/licenses/MIT",
        "citation": """```bibtex
@article{wang2024multilingual,
  title={Multilingual E5 Text Embeddings: A Technical Report},
  author={Wang, Liang and Yang, Nan and Huang, Xiaolong and Yang, Linjun and Majumder, Rangan and Wei, Furu},
  journal={arXiv preprint arXiv:2402.05672},
  year={2024}
}
```""",
    },
    "embeddinggemma": {
        "copyright": "Copyright 2025 Google LLC",
        "license_url": "http://www.apache.org/licenses/LICENSE-2.0",
        "citation": """```bibtex
@misc{embeddinggemma2_2026,
    title={EmbeddingGemma 2: Unified and Efficient Multimodal Representations},
    author={Schechter Vera, Henrique and Dua, Sahil and Team, EmbeddingGemma},
    year={2026},
    eprint={2610.37364},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2610.37364}
}
```""",
    },
}


def write_license_file(cfg: dict, out_dir: str) -> None:
    """上流モデルのライセンス本文を LICENSE として配置する"""
    credits = UPSTREAM_CREDITS.get(cfg["family"], {})
    if cfg["license"] == "mit":
        text = f"""MIT License

{credits.get('copyright', '')}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
        with open(os.path.join(out_dir, "LICENSE"), "w", encoding="utf-8") as f:
            f.write(text)
    else:
        # Apache-2.0: リポジトリ同梱のライセンス本文をそのまま使う
        shutil.copyfile("LICENSE", os.path.join(out_dir, "LICENSE"))


def build_generic_readme(model_key: str, cfg: dict, wheel_path: str, lite_config: dict, permuted: bool) -> str:
    repo_id = cfg["repo_id"]
    display = cfg["display_name"]
    hf_username = os.environ.get("HF_USERNAME") or "Chottokun"
    hf_repo_id = f"{hf_username}/{display}-lite"
    credits = UPSTREAM_CREDITS.get(cfg["family"], {})
    license_name = "MIT License" if cfg["license"] == "mit" else "Apache License, Version 2.0"

    exported_formats = ["FP32", "FP16"]
    if lite_config.get("onnx_int8_wo_fp16"):
        exported_formats.append("INT8_Wo_FP16")
    if lite_config.get("onnx_int8_wo_fp32"):
        exported_formats.append("INT8_Wo_FP32")
    if lite_config.get("onnx_int8_full"):
        exported_formats.append("INT8_Full")
    formats_str = ", ".join(exported_formats)

    modifications = [
        f"Converted original PyTorch Safetensors weights into ONNX ({formats_str}) formats (single-file, no external weight data).",
        "Converted official SentencePiece model into FlatBuffers serialization format (`.spm.fb`).",
        "Added independent inference implementation (`lite_embed.py`) decoupling from PyTorch and Transformers.",
        "Special token IDs and BOS/EOS behavior were measured from the upstream tokenizer at build time and recorded in `lite_config.json` (no hardcoding).",
    ]
    if cfg["export_target"] == "language_model":
        modifications.append(
            "Exported the text tower (`language_model`) only; its outputs on text inputs are identical to the full multimodal model."
        )
    if permuted:
        modifications.append(
            "Permuted the token embedding matrix rows into the SentencePiece-native ID space "
            "(upstream HF token IDs differ from SentencePiece IDs for this model) and appended a dedicated padding row. Position IDs are computed explicitly with the new padding ID so position semantics match the upstream model."
        )
    mod_lines = "\n".join(f"     - {m}" for m in modifications)
    citation = credits.get("citation", "")
    citation_block = f"\n### Citation\n\n{citation}\n" if citation else ""

    cpu_prec = lite_config.get("cpu_precision", "fp32")
    qmeta = lite_config.get("quantization") or {}
    cpu_note = f"- CPU 既定精度ポリシー (`cpu_precision`): `{cpu_prec}`"
    if cpu_prec in qmeta and "size_mib" in qmeta[cpu_prec]:
        qi = qmeta[cpu_prec]
        cpu_note += f" ({qi['size_mib']:.1f} MiB, mean_cos={qi['mean_cos']:.5f}, min_cos={qi['min_cos']:.5f})"
    if cpu_prec != "fp32":
        cpu_note += '（厳密な FP32 精度が必要な場合は `precision="fp32"` を指定してください）'
    else:
        opt_in_int8 = [
            p
            for p, k in (
                ("int8_wo_fp16", "onnx_int8_wo_fp16"),
                ("int8_wo_fp32", "onnx_int8_wo_fp32"),
                ("int8_full", "onnx_int8_full"),
            )
            if lite_config.get(k)
        ]
        if opt_in_int8:
            opts = " / ".join(f'`precision="{p}"`' for p in opt_in_int8)
            cpu_note += f"（軽量化が必要な場合は opt-in として {opts} を利用できます）"

    return f"""---
license: {cfg['license']}
base_model: {repo_id}
pipeline_tag: feature-extraction
tags:
- sentence-similarity
- embeddings
- sentencepiece_lite
- onnx
- zero-torch
---

# {display}-lite: Zero-Torch Embeddings with sentencepiece_lite

[`{repo_id}`](https://huggingface.co/{repo_id}) を、**PyTorch / Transformers 一切不要（Zero-Torch）** かつ **C++ コンパイル不要（事前ビルドWheel配布）** で実行できる軽量埋め込み環境です。トークナイズは SentencePiece の FlatBuffers 形式 (`.spm.fb`) を `sentencepiece_lite` で処理し、推論は ONNX Runtime で行います。

## インストール手順

```bash
uv pip install https://huggingface.co/{hf_repo_id}/resolve/main/wheels/{os.path.basename(wheel_path)} onnxruntime numpy huggingface_hub
# ローカルの wheel を使う場合:
# uv pip install wheels/{os.path.basename(wheel_path)} onnxruntime numpy huggingface_hub
```

## クイックスタート

```python
from lite_embed import LiteEmbedder
import numpy as np

# Hugging Face Hub からモデルを取得して初期化 (ローカルディレクトリを使う場合は model_dir="." を指定)
model = LiteEmbedder(repo_id="{hf_repo_id}")
# model = LiteEmbedder(model_dir=".")

q_emb = model.encode_query(["日本の首都はどこですか？"])
d_emb = model.encode_passages([
    "日本の首都は東京都です。",
    "大阪は関西地方の主要都市です。",
])

similarities = np.dot(q_emb, d_emb.T)[0]
print(f"クエリ vs 東京: {{similarities[0]:.4f}}")
print(f"クエリ vs 大阪: {{similarities[1]:.4f}}")
```

- クエリ接頭辞: `{cfg['query_prefix']}`
- 文書接頭辞: `{cfg['passage_prefix']}`
- GPU 既定精度ポリシー (`gpu_precision`): `{lite_config.get('gpu_precision', 'fp16')}` (`allow_fp16={lite_config.get('allow_fp16', True)}`)
{cpu_note}
- 特殊トークン (BOS={lite_config['bos_id']}, EOS={lite_config['eos_id']}, PAD={lite_config['pad_id']}) と付与条件は `lite_config.json` に記録されています。

---

## License

- **Base Embedding Model**: [{repo_id}](https://huggingface.co/{repo_id})
  - {credits.get('copyright', '')}
  - License: [{license_name}]({credits.get('license_url', '')})
- **Tokenizer Engine**: [Google SentencePiece Lite](https://github.com/google/sentencepiece) — Copyright 2018 Google LLC, Apache License, Version 2.0. Built and packaged as a standalone C++20 Python wheel with Safe Boundary Pre-tokenization (SBP) support.

### Notices of Modification

1. **Base Embedding Model**:
   - **Prominent Notice of Modification**:
{mod_lines}

A full copy of the base model's license is included in [LICENSE](LICENSE).
{citation_block}
#### SentencePiece (Tokenizer)
```bibtex
@inproceedings{{kudo-richardson-2018-sentencepiece,
  title = "{{S}}entence{{P}}iece: A simple and language independent subword tokenizer and detokenizer for {{N}}eural {{T}}ext {{P}}rocessing",
  author = "Kudo, Taku and Richardson, John",
  booktitle = "Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations",
  month = nov,
  year = "2018",
  address = "Brussels, Belgium",
  publisher = "Association for Computational Linguistics",
  url = "https://aclanthology.org/D18-2012",
  doi = "10.18653/v1/D18-2012",
  pages = "66--71",
}}
```
"""


def main():
    parser = argparse.ArgumentParser(description="lite 資産生成スクリプト (ruri-v3 / multilingual-e5 / embeddinggemma)")
    parser.add_argument("--model", choices=list(MODEL_CONFIGS.keys()), default="70m", help="対象モデル")
    parser.add_argument("--all", action="store_true", help="ruri-v3 の 70m/130m/310m を一括生成 (従来互換)")
    parser.add_argument("--out-root", default=None, help="出力先ルート (既定: dist_assets)")
    parser.add_argument("--skip-int8", action="store_true", help="INT8 量子化ステップをスキップする (FP32/FP16 のみ生成)")
    parser.add_argument("--skip-int8-full", action="store_true", help="INT8_Full をスキップし INT8_Wo_FP16 / INT8_Wo_FP32 のみ生成する")
    parser.add_argument("--int8-wo-fp16-threshold", type=float, default=None, help="INT8_Wo_FP16 の平均 cos 合格閾値 (既定: 0.99)")
    parser.add_argument("--int8-wo-fp16-min-threshold", type=float, default=None, help="INT8_Wo_FP16 の最小 cos 下限閾値 (既定: モデル設定値)")
    parser.add_argument("--int8-wo-fp32-threshold", type=float, default=None, help="INT8_Wo_FP32 の平均 cos 合格閾値 (既定: 0.99)")
    parser.add_argument("--int8-wo-fp32-min-threshold", type=float, default=None, help="INT8_Wo_FP32 の最小 cos 下限閾値 (既定: モデル設定値)")
    parser.add_argument("--int8-full-threshold", type=float, default=None, help="INT8_Full の平均 cos 合格閾値 (既定: 0.97)")
    parser.add_argument("--int8-full-min-threshold", type=float, default=None, help="INT8_Full の最小 cos 下限閾値 (既定: モデル設定値)")
    parser.add_argument("--keep-failed-int8-full", action="store_true", help="閾値未満の model_int8_full.onnx も削除せず保持する")
    args = parser.parse_args()

    spm_to_fb_bin, wheel_path = ensure_sentencepiece_tools_and_wheel()

    export_kwargs = dict(
        out_root=args.out_root,
        skip_int8=args.skip_int8,
        skip_int8_full=args.skip_int8_full,
        int8_wo_fp16_threshold=args.int8_wo_fp16_threshold,
        int8_wo_fp16_min_threshold=args.int8_wo_fp16_min_threshold,
        int8_wo_fp32_threshold=args.int8_wo_fp32_threshold,
        int8_wo_fp32_min_threshold=args.int8_wo_fp32_min_threshold,
        int8_full_threshold=args.int8_full_threshold,
        int8_full_min_threshold=args.int8_full_min_threshold,
        keep_failed_int8_full=args.keep_failed_int8_full,
    )

    if args.all:
        for k in ["70m", "130m", "310m"]:
            export_model(k, spm_to_fb_bin, wheel_path, **export_kwargs)
    else:
        export_model(args.model, spm_to_fb_bin, wheel_path, **export_kwargs)


if __name__ == "__main__":
    main()
