"""ONNX エクスポート・量子化・外部データ残存防止・検証ユーティリティ"""
import hashlib
import os
import re
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import onnx
from onnx import helper, numpy_helper


def cleanup_external_data(onnx_path: str) -> None:
    """不要な外部重みファイル (*.onnx.data / *.onnx_data) が残存していれば削除する"""
    for suffix in (".data", "_data"):
        data_path = onnx_path + suffix
        if os.path.exists(data_path):
            os.remove(data_path)
            print(f"不要な外部データファイルを削除しました: {data_path}")


def sanitize_fp16_cast_nodes(fp16_model: onnx.ModelProto) -> int:
    """FP16 変換後に value_info が FLOAT16 なのに to 属性が FLOAT のまま残った Cast ノードを補正する"""
    vi_types = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in list(fp16_model.graph.value_info)
        + list(fp16_model.graph.output)
        + list(fp16_model.graph.input)
    }
    fixed_count = 0
    for node in fp16_model.graph.node:
        if node.op_type == "Cast" and node.output:
            if vi_types.get(node.output[0]) == onnx.TensorProto.FLOAT16:
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT:
                        attr.i = onnx.TensorProto.FLOAT16
                        fixed_count += 1
    return fixed_count


def verify_inline_onnx(onnx_path: str) -> None:
    """ONNX ファイルが外部データ参照を持たず、型・形状チェックにも合格することを検証する"""
    model_proto = onnx.load(onnx_path, load_external_data=False)
    external_tensors = [
        t.name for t in model_proto.graph.initializer
        if t.data_location == onnx.TensorProto.EXTERNAL
    ]
    if external_tensors:
        raise RuntimeError(
            f"{onnx_path} に外部データ参照が {len(external_tensors)} 件残っています: {external_tensors[:5]}"
        )
    cleanup_external_data(onnx_path)
    onnx.checker.check_model(onnx_path, full_check=True)


# アーキテクチャ横断の Wo (出力射影) 名判定パターン。
# 単語境界に相当する区切り (先頭/末尾 または 英数字以外の記号) で判定し、
# "Word", "Worker", "two_proj" などの部分文字列による誤検出を防ぐ。
_WO_NAME_PATTERNS: Tuple[re.Pattern, ...] = (
    # ModernBERT / ruri-v3: attn.Wo / mlp.Wo
    re.compile(r"(?:^|[^A-Za-z0-9])Wo(?:$|[^A-Za-z0-9])"),
    # BERT / XLM-R: attention.output.dense / (mlp側) output.dense (intermediate は呼び出し側で除外)
    re.compile(r"(?:^|[^A-Za-z0-9])attention\.output\.dense(?:$|[^A-Za-z0-9])"),
    re.compile(r"(?:^|[^A-Za-z0-9])output\.dense(?:$|[^A-Za-z0-9])"),
    # Gemma 系: o_proj / down_proj
    re.compile(r"(?:^|[^A-Za-z0-9])(?:o_proj|down_proj)(?:$|[^A-Za-z0-9])"),
)

_FFN_INTERMEDIATE_NAME_PATTERNS: Tuple[re.Pattern, ...] = (
    # BERT / XLM-R: intermediate.dense
    re.compile(r"(?:^|[^A-Za-z0-9])intermediate\.dense(?:$|[^A-Za-z0-9])"),
    # ModernBERT / ruri-v3: mlp.Wi
    re.compile(r"(?:^|[^A-Za-z0-9])Wi(?:$|[^A-Za-z0-9])"),
    # Gemma / Llama 系: up_proj / gate_proj
    re.compile(r"(?:^|[^A-Za-z0-9])(?:up_proj|gate_proj)(?:$|[^A-Za-z0-9])"),
)


def _is_ffn_intermediate_name(text: str) -> bool:
    """ノード名 / initializer 名 / 復元済みパラメータ名が FFN 中間射影層に該当するか判定する。"""
    if not text:
        return False
    return any(pat.search(text) for pat in _FFN_INTERMEDIATE_NAME_PATTERNS)


def find_ffn_intermediate_matmul_nodes(
    model_or_path: Union[str, onnx.ModelProto],
    *,
    weight_name_map: Optional[Dict[str, str]] = None,
) -> List[str]:
    """FFN 中間射影層 (例: BERT/XLM-R の intermediate.dense) に該当する MatMul ノード名を抽出する。"""
    model = onnx.load(model_or_path) if isinstance(model_or_path, str) else model_or_path
    found: List[str] = []
    seen = set()
    for node in model.graph.node:
        if node.op_type != "MatMul" or not node.name or node.name in seen:
            continue
        matched = _is_ffn_intermediate_name(node.name)
        if not matched:
            for inp in node.input:
                if _is_ffn_intermediate_name(inp):
                    matched = True
                    break
                if weight_name_map and inp in weight_name_map:
                    if _is_ffn_intermediate_name(weight_name_map[inp]):
                        matched = True
                        break
        if matched:
            found.append(node.name)
            seen.add(node.name)
    return found


def _is_wo_name(text: str) -> bool:
    """ノード名 / initializer 名 / 復元済みパラメータ名が Wo (出力射影) に該当するか判定する。"""
    if not text:
        return False
    # BERT/XLM-R の intermediate.dense や誤一致しやすい中間層を明示除外
    if "intermediate" in text.lower():
        return False
    return any(pat.search(text) for pat in _WO_NAME_PATTERNS)


def _tensor_sha1_fp32(arr: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(arr, dtype=np.float32).tobytes(), usedforsecurity=False).hexdigest()


def build_weight_name_map(
    torch_model: Any,
    model_or_path: Union[str, onnx.ModelProto],
) -> Dict[str, str]:
    """2次元重みテンソルのハッシュ照合により ONNX initializer 名 -> PyTorch パラメータ名を復元する。

    PyTorch 2.x Dynamo ONNX エクスポータで initializer 名が val_xxx 等に正規化された場合に、
    元の重み (および転置形) のハッシュで名前を復元し、名前ベースの Wo 検出を再利用できるようにする。
    """
    onnx_model = onnx.load(model_or_path) if isinstance(model_or_path, str) else model_or_path
    hash_to_param: Dict[str, str] = {}
    ambiguous: set = set()

    for name, param in torch_model.named_parameters():
        if getattr(param, "ndim", 0) != 2:
            continue
        arr = param.detach().float().cpu().numpy()
        for key in (_tensor_sha1_fp32(arr), _tensor_sha1_fp32(arr.T)):
            if key in hash_to_param and hash_to_param[key] != name:
                ambiguous.add(key)
            else:
                hash_to_param[key] = name

    for key in ambiguous:
        hash_to_param.pop(key, None)

    init_to_param: Dict[str, str] = {}
    for init in onnx_model.graph.initializer:
        if init.data_type != onnx.TensorProto.FLOAT or len(init.dims) != 2:
            continue
        arr = numpy_helper.to_array(init)
        pname = hash_to_param.get(_tensor_sha1_fp32(arr))
        if pname:
            init_to_param[init.name] = pname
    return init_to_param


def validate_wo_node_count(
    wo_nodes: Sequence[str],
    expected_num_layers: Optional[int],
    per_layer: int = 2,
) -> Tuple[bool, Optional[int], int]:
    """検出した Wo ノード数が期待件数 (通常 2 * num_layers) と一致するか検査する。

    Returns:
        (ok, expected_count, actual_count)
    """
    actual = len(wo_nodes)
    if expected_num_layers is None or expected_num_layers <= 0:
        return True, None, actual
    expected = int(expected_num_layers) * int(per_layer)
    return actual == expected, expected, actual


def find_wo_matmul_nodes(
    model_or_path: Union[str, onnx.ModelProto],
    hidden_size: Optional[int] = None,
    *,
    allow_shape_fallback: bool = False,
    weight_name_map: Optional[Dict[str, str]] = None,
    expected_num_layers: Optional[int] = None,
    strict_count_check: bool = False,
) -> List[str]:
    """各アーキテクチャの Wo (出力射影) に該当する MatMul ノード名を抽出する。

    対応する名前パターン (単語境界相当で誤一致を防止):
      - ModernBERT / ruri-v3: Wo (attn.Wo / mlp.Wo)
      - BERT / XLM-R: attention.output.dense / output.dense (intermediate は除外)
      - Gemma 系: o_proj / down_proj

    検出優先順位:
      1. 名前ベース検出 (ノード名・入力名)。
      2. weight_name_map (build_weight_name_map の出力) が渡されていれば、
         正規化された initializer 名から復元したパラメータ名で再検出。
      3. allow_shape_fallback=True が明示された場合のみ (融合 Wqkv 前提のモデル限定)、
         2次元 FLOAT initializer の dims[1] == hidden_size かつ dims[0] >= hidden_size で抽出。
         BERT/XLM-R 等では q/k/v も [H, H] のため誤除外を招くので既定は False。

    strict_count_check=True かつ expected_num_layers が指定されている場合、
    検出数が 2 * expected_num_layers と一致しなければ警告を出して空リストを返す。
    """
    model = onnx.load(model_or_path) if isinstance(model_or_path, str) else model_or_path

    def _collect_by_names(use_weight_map: bool) -> List[str]:
        found: List[str] = []
        seen = set()
        for node in model.graph.node:
            if node.op_type != "MatMul" or not node.name or node.name in seen:
                continue
            matched = _is_wo_name(node.name)
            if not matched:
                for inp in node.input:
                    if _is_wo_name(inp):
                        matched = True
                        break
                    if use_weight_map and weight_name_map and inp in weight_name_map:
                        if _is_wo_name(weight_name_map[inp]):
                            matched = True
                            break
            if matched:
                found.append(node.name)
                seen.add(node.name)
        return found

    wo_nodes = _collect_by_names(use_weight_map=False)
    if not wo_nodes and weight_name_map:
        wo_nodes = _collect_by_names(use_weight_map=True)

    if not wo_nodes and allow_shape_fallback:
        # 融合 Wqkv モデル向けの形状フォールバック (呼び出し側が明示許可した場合のみ)
        resolved_hidden = hidden_size
        if resolved_hidden is None and model.graph.output:
            dims = model.graph.output[0].type.tensor_type.shape.dim
            if dims and dims[-1].dim_value > 0:
                resolved_hidden = int(dims[-1].dim_value)
        if resolved_hidden:
            init_map = {
                init.name: list(init.dims)
                for init in model.graph.initializer
                if init.data_type == onnx.TensorProto.FLOAT and len(init.dims) == 2
            }
            seen = set()
            for node in model.graph.node:
                if node.op_type != "MatMul" or not node.name or node.name in seen:
                    continue
                for inp in node.input:
                    dims = init_map.get(inp)
                    if dims is not None and dims[1] == resolved_hidden and dims[0] >= resolved_hidden:
                        wo_nodes.append(node.name)
                        seen.add(node.name)
                        break

    if strict_count_check and expected_num_layers is not None:
        ok, expected, actual = validate_wo_node_count(wo_nodes, expected_num_layers)
        if not ok:
            print(
                f"  [warn] Wo 除外ノード数の不一致を検知: 検出={actual}, 期待={expected} "
                f"(layers={expected_num_layers} * 2)。安全のため空リストを返します。"
            )
            return []

    return wo_nodes


def compress_nodes_weights_to_fp16(
    in_path: str,
    out_path: str,
    target_node_names: Sequence[str],
) -> Dict[str, int]:
    """指定ノード群が参照する FP32 initializer 重みを FP16 化し、先頭に Cast(to=FLOAT) を挿入する。

    INT8 量子化から除外した Wo 層などの FP32 重みを FP16 で格納することで、
    数値精度 (FP32 演算) を維持したままファイルサイズを大幅に削減する。
    """
    target_set = set(target_node_names)
    model = onnx.load(in_path)
    graph = model.graph

    init_map = {init.name: init for init in graph.initializer}
    target_init_names: List[str] = []
    seen_inits = set()
    for node in graph.node:
        if node.name in target_set:
            for inp in node.input:
                if inp in init_map and inp not in seen_inits:
                    if init_map[inp].data_type == onnx.TensorProto.FLOAT:
                        target_init_names.append(inp)
                        seen_inits.add(inp)

    if not target_init_names:
        cleanup_external_data(out_path)
        onnx.save(model, out_path, save_as_external_data=False)
        verify_inline_onnx(out_path)
        return {"converted_tensors": 0, "bytes_saved_est": 0}

    converted_set = set(target_init_names)
    new_initializers = [init for init in graph.initializer if init.name not in converted_set]
    cast_nodes = []
    bytes_saved = 0

    for idx, orig_name in enumerate(target_init_names):
        orig_init = init_map[orig_name]
        arr_fp32 = numpy_helper.to_array(orig_init)
        arr_fp16 = arr_fp32.astype(np.float16)
        fp16_name = f"{orig_name}__fp16"
        new_initializers.append(numpy_helper.from_array(arr_fp16, name=fp16_name))
        cast_nodes.append(
            helper.make_node(
                "Cast",
                inputs=[fp16_name],
                outputs=[orig_name],
                name=f"Cast_wo_fp16_to_fp32_{idx}",
                to=onnx.TensorProto.FLOAT,
            )
        )
        bytes_saved += int(arr_fp32.nbytes - arr_fp16.nbytes)

    del graph.initializer[:]
    graph.initializer.extend(new_initializers)

    # 変換済み重みに対応する古い value_info があれば除去して型チェック競合を防ぐ
    kept_vi = [vi for vi in graph.value_info if vi.name not in converted_set]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)

    # Cast ノードの入力はすべて initializer のためグラフ先頭に配置してトポロジ順を保つ
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing_nodes)

    cleanup_external_data(out_path)
    onnx.save(model, out_path, save_as_external_data=False)
    verify_inline_onnx(out_path)
    return {
        "converted_tensors": len(target_init_names),
        "bytes_saved_est": bytes_saved,
    }


def quantize_dynamic_int8(
    fp32_onnx_path: str,
    out_onnx_path: str,
    nodes_to_exclude: Optional[Sequence[str]] = None,
    compress_excluded_to_fp16: bool = False,
    op_types_to_quantize: Optional[Iterable[str]] = None,
) -> Dict[str, int]:
    """FP32 ONNX モデルを動的 INT8 量子化する。

    - 古い value_info を一時ファイル上でクリアしてから quantize_dynamic を呼ぶことで
      onnxruntime.quantization の形状推論エラーを防ぐ。
    - nodes_to_exclude と compress_excluded_to_fp16=True を併用すると、
      除外ノードの FP32 重みを FP16 格納 + Cast(to=FLOAT) に圧縮した INT8_Wo_FP16 を生成する。
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    op_types = list(op_types_to_quantize) if op_types_to_quantize is not None else ["MatMul", "Gather"]
    exclude_list = list(nodes_to_exclude) if nodes_to_exclude else []

    with tempfile.TemporaryDirectory() as tmpdir:
        cleaned_fp32 = os.path.join(tmpdir, "model_clean.onnx")
        m = onnx.load(fp32_onnx_path)
        m.graph.ClearField("value_info")
        onnx.save(m, cleaned_fp32, save_as_external_data=False)

        raw_quant_path = (
            os.path.join(tmpdir, "model_int8_raw.onnx")
            if (compress_excluded_to_fp16 and exclude_list)
            else out_onnx_path
        )
        cleanup_external_data(raw_quant_path)

        quantize_dynamic(
            model_input=cleaned_fp32,
            model_output=raw_quant_path,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=op_types,
            nodes_to_exclude=exclude_list or None,
        )

        fp16_stats = {"converted_tensors": 0, "bytes_saved_est": 0}
        if compress_excluded_to_fp16 and exclude_list:
            fp16_stats = compress_nodes_weights_to_fp16(
                raw_quant_path,
                out_onnx_path,
                exclude_list,
            )
        else:
            verify_inline_onnx(out_onnx_path)

    return {
        "excluded_nodes": len(exclude_list),
        "fp16_compressed_tensors": fp16_stats["converted_tensors"],
        "fp16_bytes_saved_est": fp16_stats["bytes_saved_est"],
        "size_bytes": os.path.getsize(out_onnx_path),
    }


def evaluate_onnx_cosine(
    ref_onnx_path: str,
    target_onnx_path: str,
    batch_token_ids: Sequence[Sequence[int]],
    pad_id: int,
    num_threads: int = 2,
    pooling: str = "mean",
) -> Tuple[float, float]:
    """2 つの ONNX モデルを CPU で推論し、プーリング + L2 正規化後のコサイン類似度 (mean, min) を返す。

    NOTE: 現在は pooling="mean" (Mean Pooling) のみ対応。CLS プーリング系は未対応。
    """
    import onnxruntime as ort

    if pooling != "mean":
        raise ValueError(f"evaluate_onnx_cosine は現在 pooling='mean' のみ対応です (指定値: {pooling!r})")
    if not batch_token_ids:
        raise ValueError("batch_token_ids は 1 件以上指定してください")

    seq_len = max(len(ids) for ids in batch_token_ids)
    input_ids = np.full((len(batch_token_ids), seq_len), fill_value=pad_id, dtype=np.int64)
    attention_mask = np.zeros((len(batch_token_ids), seq_len), dtype=np.int64)
    for idx, ids in enumerate(batch_token_ids):
        input_ids[idx, :len(ids)] = ids
        attention_mask[idx, :len(ids)] = 1

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def _run_embeddings(path: str) -> np.ndarray:
        sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        hidden = sess.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})[0].astype(np.float32)
        mask = attention_mask[:, :, np.newaxis].astype(np.float32)
        pooled = np.sum(hidden * mask, axis=1) / np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), a_min=1e-12, a_max=None)
        return pooled / norms

    ref_emb = _run_embeddings(ref_onnx_path)
    tgt_emb = _run_embeddings(target_onnx_path)
    cos = np.sum(ref_emb * tgt_emb, axis=1)
    return float(np.mean(cos)), float(np.min(cos))
