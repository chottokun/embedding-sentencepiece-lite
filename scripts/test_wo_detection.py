"""合成 ONNX グラフでの Wo 検出ユニットテスト (オフライン・PyTorch/Transformers 非依存)

実行例:
  uv run --with "onnx" --with "numpy" python scripts/test_wo_detection.py
"""
import os
import sys
import unittest

import numpy as np
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_utils import (  # noqa: E402
    build_weight_name_map,
    find_ffn_intermediate_matmul_nodes,
    find_wo_matmul_nodes,
    validate_wo_node_count,
)


class _DummyParam:
    """PyTorch Parameter 互換の軽量テストダミー (torch 非依存)。"""

    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr)
        self.ndim = self._arr.ndim

    def detach(self):
        return self

    def float(self):
        return _DummyParam(self._arr.astype(np.float32))

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class _DummyModel:
    def __init__(self, params):
        self._params = params

    def named_parameters(self):
        return list(self._params)


def _make_matmul_graph(specs, hidden_size=64):
    """(node_name, weight_name, shape) のリストから合成 ONNX グラフを作る。"""
    nodes = []
    inits = []
    x_name = "x"
    cur = x_name
    for idx, (node_name, w_name, shape) in enumerate(specs):
        w = np.zeros(shape, dtype=np.float32)
        inits.append(numpy_helper.from_array(w, name=w_name))
        out_name = f"out_{idx}"
        nodes.append(helper.make_node("MatMul", inputs=[cur, w_name], outputs=[out_name], name=node_name))
        cur = out_name
    graph = helper.make_graph(
        nodes,
        "synthetic_wo_test",
        [helper.make_tensor_value_info(x_name, TensorProto.FLOAT, [1, 4, hidden_size])],
        [helper.make_tensor_value_info(cur, TensorProto.FLOAT, [1, 4, hidden_size])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    return model


class TestWoDetection(unittest.TestCase):
    def test_modernbert_named(self):
        H, I = 64, 192
        model = _make_matmul_graph(
            [
                ("layers_0_attn_Wqkv_MatMul", "layers.0.attn.Wqkv.weight", (H, 3 * H)),
                ("layers_0_attn_Wo_MatMul", "layers.0.attn.Wo.weight", (H, H)),
                ("layers_0_mlp_Wi_MatMul", "layers.0.mlp.Wi.weight", (H, 2 * I)),
                ("layers_0_mlp_Wo_MatMul", "layers.0.mlp.Wo.weight", (I, H)),
            ],
            hidden_size=H,
        )
        wo = find_wo_matmul_nodes(model, hidden_size=H, allow_shape_fallback=False, expected_num_layers=1, strict_count_check=True)
        self.assertEqual(wo, ["layers_0_attn_Wo_MatMul", "layers_0_mlp_Wo_MatMul"])

    def test_modernbert_normalized_shape_fallback_guard(self):
        H, I = 64, 192
        model = _make_matmul_graph(
            [
                ("node_MatMul_0", "val_0", (H, 3 * H)),
                ("node_MatMul_1", "val_1", (H, H)),
                ("node_MatMul_2", "val_2", (H, 2 * I)),
                ("node_MatMul_3", "val_3", (I, H)),
            ],
            hidden_size=H,
        )
        # 既定 (allow_shape_fallback=False) では誤除外防止のため空
        wo_off = find_wo_matmul_nodes(model, hidden_size=H)
        self.assertEqual(wo_off, [])
        # 融合 Wqkv モデルで明示許可すると 2 件を検出
        wo_on = find_wo_matmul_nodes(model, hidden_size=H, allow_shape_fallback=True, expected_num_layers=1, strict_count_check=True)
        self.assertEqual(wo_on, ["node_MatMul_1", "node_MatMul_3"])

    def test_bert_named_excludes_only_output_dense(self):
        H, I = 64, 256
        model = _make_matmul_graph(
            [
                ("mm_q", "encoder.layer.0.attention.self.query.weight", (H, H)),
                ("mm_k", "encoder.layer.0.attention.self.key.weight", (H, H)),
                ("mm_v", "encoder.layer.0.attention.self.value.weight", (H, H)),
                ("mm_attn_out", "encoder.layer.0.attention.output.dense.weight", (H, H)),
                ("mm_fc1", "encoder.layer.0.intermediate.dense.weight", (H, I)),
                ("mm_fc2", "encoder.layer.0.output.dense.weight", (I, H)),
            ],
            hidden_size=H,
        )
        wo = find_wo_matmul_nodes(model, hidden_size=H, expected_num_layers=1, strict_count_check=True)
        self.assertEqual(wo, ["mm_attn_out", "mm_fc2"])

    def test_bert_normalized_no_false_positives_without_fallback(self):
        H, I = 64, 256
        model = _make_matmul_graph(
            [
                ("node_MatMul_0", "val_0", (H, H)),  # q
                ("node_MatMul_1", "val_1", (H, H)),  # k
                ("node_MatMul_2", "val_2", (H, H)),  # v
                ("node_MatMul_3", "val_3", (H, H)),  # attn.out
                ("node_MatMul_4", "val_4", (H, I)),  # fc1
                ("node_MatMul_5", "val_5", (I, H)),  # fc2
            ],
            hidden_size=H,
        )
        # 形状フォールバック無効時は q/k/v を誤除外しない
        self.assertEqual(find_wo_matmul_nodes(model, hidden_size=H, allow_shape_fallback=False), [])
        # weight_name_map を渡すと正確に 2 件復元できる
        wmap = {
            "val_0": "encoder.layer.0.attention.self.query.weight",
            "val_1": "encoder.layer.0.attention.self.key.weight",
            "val_2": "encoder.layer.0.attention.self.value.weight",
            "val_3": "encoder.layer.0.attention.output.dense.weight",
            "val_4": "encoder.layer.0.intermediate.dense.weight",
            "val_5": "encoder.layer.0.output.dense.weight",
        }
        wo = find_wo_matmul_nodes(model, hidden_size=H, weight_name_map=wmap, expected_num_layers=1, strict_count_check=True)
        self.assertEqual(wo, ["node_MatMul_3", "node_MatMul_5"])

    def test_gemma_named(self):
        H, I = 64, 256
        model = _make_matmul_graph(
            [
                ("mm_q", "layers.0.self_attn.q_proj.weight", (H, H)),
                ("mm_k", "layers.0.self_attn.k_proj.weight", (H, 32)),
                ("mm_v", "layers.0.self_attn.v_proj.weight", (H, 32)),
                ("mm_o", "layers.0.self_attn.o_proj.weight", (H, H)),
                ("mm_gate", "layers.0.mlp.gate_proj.weight", (H, I)),
                ("mm_up", "layers.0.mlp.up_proj.weight", (H, I)),
                ("mm_down", "layers.0.mlp.down_proj.weight", (I, H)),
            ],
            hidden_size=H,
        )
        wo = find_wo_matmul_nodes(model, hidden_size=H, expected_num_layers=1, strict_count_check=True)
        self.assertEqual(wo, ["mm_o", "mm_down"])

    def test_accidental_wo_substrings_ignored(self):
        H = 64
        model = _make_matmul_graph(
            [
                ("mm_word", "WordEmbeddingProj.weight", (H, H)),
                ("mm_worker", "WorkerHead.weight", (H, H)),
                ("mm_two", "two_proj.weight", (H, H)),
                ("mm_lower", "my_wo_helper.weight", (H, H)),
                ("mm_real_o", "layers.0.attn.Wo.weight", (H, H)),
                ("mm_real_mlp", "layers.0.mlp.Wo.weight", (H, H)),
            ],
            hidden_size=H,
        )
        wo = find_wo_matmul_nodes(model, hidden_size=H, expected_num_layers=1, strict_count_check=True)
        self.assertEqual(wo, ["mm_real_o", "mm_real_mlp"])

    def test_strict_count_check_skips_on_mismatch(self):
        H = 64
        model = _make_matmul_graph(
            [("mm_real_o", "layers.0.attn.Wo.weight", (H, H))],
            hidden_size=H,
        )
        wo = find_wo_matmul_nodes(model, hidden_size=H, expected_num_layers=1, strict_count_check=True)
        self.assertEqual(wo, [])
        ok, expected, actual = validate_wo_node_count(["mm_real_o"], expected_num_layers=1)
        self.assertFalse(ok)
        self.assertEqual(expected, 2)
        self.assertEqual(actual, 1)

    def test_build_weight_name_map_exact_transpose_and_ambiguous(self):
        rng = np.random.default_rng(42)
        w_direct = rng.standard_normal((8, 16)).astype(np.float32)
        w_transposed = rng.standard_normal((16, 8)).astype(np.float32)
        w_shared = rng.standard_normal((8, 8)).astype(np.float32)
        w_bias = rng.standard_normal((8,)).astype(np.float32)

        dummy_torch = _DummyModel([
            ("layer.0.attn.Wo.weight", _DummyParam(w_direct)),
            ("layer.0.mlp.Wo.weight", _DummyParam(w_transposed)),
            ("layer.0.shared_a.weight", _DummyParam(w_shared)),
            ("layer.0.shared_b.weight", _DummyParam(w_shared.copy())),
            ("layer.0.bias", _DummyParam(w_bias)),
        ])

        inits = [
            numpy_helper.from_array(w_direct, name="val_direct"),
            numpy_helper.from_array(w_transposed.T, name="val_transposed"),
            numpy_helper.from_array(w_shared, name="val_shared"),
            numpy_helper.from_array(w_bias, name="val_bias"),
        ]
        nodes = [
            helper.make_node("MatMul", ["x", "val_direct"], ["o1"], name="n1"),
            helper.make_node("MatMul", ["o1", "val_transposed"], ["o2"], name="n2"),
            helper.make_node("MatMul", ["o2", "val_shared"], ["o3"], name="n3"),
        ]
        graph = helper.make_graph(
            nodes,
            "weight_map_test",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 8])],
            [helper.make_tensor_value_info("o3", TensorProto.FLOAT, [1, 2, 8])],
            initializer=inits,
        )
        onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])

        wmap = build_weight_name_map(dummy_torch, onnx_model)
        self.assertEqual(wmap.get("val_direct"), "layer.0.attn.Wo.weight")
        self.assertEqual(wmap.get("val_transposed"), "layer.0.mlp.Wo.weight")
        self.assertNotIn("val_shared", wmap)  # 共有重みは曖昧なため除外
        self.assertNotIn("val_bias", wmap)    # 1次元は対象外

    def test_ffn_intermediate_detection(self):
        H, I = 64, 256
        model = _make_matmul_graph(
            [
                ("mm_attn_out", "encoder.layer.0.attention.output.dense.weight", (H, H)),
                ("mm_fc1", "encoder.layer.0.intermediate.dense.weight", (H, I)),
                ("mm_fc2", "encoder.layer.0.output.dense.weight", (I, H)),
            ],
            hidden_size=H,
        )
        wo = find_wo_matmul_nodes(model, hidden_size=H, expected_num_layers=1, strict_count_check=True)
        inter = find_ffn_intermediate_matmul_nodes(model)
        self.assertEqual(wo, ["mm_attn_out", "mm_fc2"])
        self.assertEqual(inter, ["mm_fc1"])
        self.assertEqual(sorted(set(wo) | set(inter)), ["mm_attn_out", "mm_fc1", "mm_fc2"])

    def test_ffn_intermediate_detection_with_weight_map(self):
        H, I = 64, 256
        model = _make_matmul_graph(
            [
                ("n0", "val_0", (H, H)),
                ("n1", "val_1", (H, I)),
                ("n2", "val_2", (I, H)),
            ],
            hidden_size=H,
        )
        wmap = {
            "val_0": "encoder.layer.0.attention.output.dense.weight",
            "val_1": "encoder.layer.0.intermediate.dense.weight",
            "val_2": "encoder.layer.0.output.dense.weight",
        }
        self.assertEqual(find_ffn_intermediate_matmul_nodes(model), [])
        self.assertEqual(find_ffn_intermediate_matmul_nodes(model, weight_name_map=wmap), ["n1"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
