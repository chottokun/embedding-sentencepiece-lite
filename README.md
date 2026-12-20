# embedding-sentencepiece-lite

[English](README_en.md) | [日本語](README.md)

PyTorch や Transformers に依存せず、**`sentencepiece_lite` + `onnxruntime` + `numpy`** の軽量な依存関係のみで動作するテキスト埋め込み（Embedding）およびリランカー（Cross-Encoder）推論環境・アセット生成ファクトリです。

- **対応モデル**:
  - **Ruri-v3 シリーズ (ModernBERT-Ja アーキテクチャ)**: 日本語特化の高性能埋め込み & リランカー
  - **multilingual-e5-base**: 多言語対応の高精度テキスト埋め込み (MIT License)
  - **embeddinggemma-2**: Google の最新軽量埋め込みモデルのテキスト塔 (Apache-2.0)
- **Hugging Face モデルリポジトリ**:
  - **30m 埋め込み (256次元)**: [`Chottokun/ruri-v3-30m-lite`](https://huggingface.co/Chottokun/ruri-v3-30m-lite)
  - **70m 埋め込み (384次元)**: [`Chottokun/ruri-v3-70m-lite`](https://huggingface.co/Chottokun/ruri-v3-70m-lite)
  - **130m 埋め込み (512次元)**: [`Chottokun/ruri-v3-130m-lite`](https://huggingface.co/Chottokun/ruri-v3-130m-lite)
  - **310m 埋め込み (768次元)**: [`Chottokun/ruri-v3-310m-lite`](https://huggingface.co/Chottokun/ruri-v3-310m-lite)
  - **310m リランカー (Cross-Encoder)**: [`Chottokun/ruri-v3-reranker-310m-lite`](https://huggingface.co/Chottokun/ruri-v3-reranker-310m-lite)
  - **multilingual-e5-base**: [`Chottokun/multilingual-e5-base-lite`](https://huggingface.co/Chottokun/multilingual-e5-base-lite) (ローカル/HF配布対応)
  - **embeddinggemma-2**: [`Chottokun/embeddinggemma-2-lite`](https://huggingface.co/Chottokun/embeddinggemma-2-lite) (ローカル/HF配布対応)

**ナビゲーション**: [特徴と技術的アプローチ](#技術的アプローチと解決する課題) | [性能評価要約](#性能評価要約) | [埋め込みの利用方法](#埋め込みモデルの利用方法encode) | [リランカーの利用方法](#リランカーの利用方法rerank) | [Docker Compose で起動](#docker-compose-による-api-サーバー起動) | [開発・検証手順](#開発検証ビルド手順開発者向け) | [ライセンス・帰属表示](#ライセンス再配布条件-apache-license-20)

---

## 技術的アプローチと解決する課題

| 従来の PyTorch / Transformers 構成 | 本実装（Zero-Torch 構成） | 技術的要因と特性 |
|---|---|---|
| **パッケージ容量の肥大化**<br>（PyTorch 等で数GB消費） | **軽量フットプリント**<br>（実行環境 約70〜100MB） | 実行時依存を `sentencepiece_lite`, `onnxruntime`, `numpy`, `huggingface_hub` に限定。コンテナサイズ縮小とコールドスタートを短縮。 |
| **SentencePiece のビルド環境依存**<br>（CMake/gcc等のコンパイルが必要） | **事前ビルド済み `abi3` Wheel の提供** | Python 3.11+ 共通の単一 `cp311-abi3` Wheel（`.whl`）を GitHub Releases で提供し、C++ コンパイル不要で即時導入可能。 |
| **前処理（トークナイズ）の遅延**<br>（GPUが遊休する要因） | **C++20 によるゼロコピー前処理** | FlatBuffers（`mmap`）および Safe Boundary Pre-tokenization（SBP）により、1文あたり約 3.4 µs で処理。 |
| **旧世代 GPU での FP16 遅延**<br>（Pascal 世代等の制約） | **ハードウェア適応型自動切り替え** | `ctypes` で GPU Compute Capability を判定。7.0 以上は FP16、7.0 未満または CPU は FP32 を自動選択。 |
| **自作ラッパーによる数値乖離の懸念** | **数学的等価性の検証済み** | PyTorch 公式出力（Mean Pooling + L2正規化）とのコサイン類似度 1.0000 を全モデルで実機検証。 |
| **完全オフライン環境での稼働** | **ローカル優先（Local-first）解決** | 明示指定ディレクトリや配布フォルダ内に資産があれば、`HF_HUB_OFFLINE=1` 下でも Hub API を一切呼ばずに完全オフライン稼働。 |

---

## ディレクトリ構成

```text
embedding-sentencepiece-lite/
├── AGENTS.md                  # 厳格な開発制約・セキュリティ方針 (uv利用・秘密情報保護)
├── .gitignore                 # 巨大モデル重み・秘密情報・キャッシュの除外設定
├── .env.example               # 環境変数テンプレート (HF_TOKEN 等)
├── Dockerfile                 # Zero-Torch API サーバー用コンテナ定義 (cpu / gpu 切替)
├── docker-compose.yml         # CPU / GPU プロファイル対応 Docker Compose 設定
├── .github/workflows/
│   ├── ci.yml                 # cp311-abi3 ビルド・Python 3.11〜3.13 検証・脆弱性チェック
│   └── release.yml            # タグプッシュ時の GitHub Releases 自動公開
├── packages/
│   └── sentencepiece_lite/    # CPython Stable ABI (cp311-abi3) 拡張ソース (sbp_module.cc 等)
├── server/
│   └── app.py                 # FastAPI 推論 API サーバー (/health, /v1/embeddings, /v1/rerank)
├── docs/
│   ├── benchmark.md           # 埋め込みモデルの性能評価レポート
│   └── reranker_benchmark.md  # リランカーモデルの性能評価・トレードオフ考察レポート
├── dist_assets/               # 配布用資産 (Hugging Face リポジトリ配信用)
│   ├── README.md              # Hugging Face モデルカード
│   ├── ruri_v3_lite.py        # 埋め込み推論ラッパー (PyTorch非依存, LiteEmbedder別名対応)
│   ├── ruri_v3_hybrid_lite.py # 任意の BM25 ハイブリッド検索ラッパー (bm25s は遅延import)
│   ├── ruri_v3_reranker_lite.py # リランカー推論ラッパー (PyTorch非依存, 約310行)
│   ├── ruri_v3_30m.spm.fb     # FlatBuffers 形式トークナイザー辞書 (4.57MB)
│   ├── tokenizer.model        # 元の SentencePiece 辞書
│   ├── model.onnx             # FP32 ONNX モデル
│   ├── model_fp16.onnx        # FP16 ONNX モデル
│   └── wheels/                # 事前ビルド済み sentencepiece_lite wheel
└── scripts/
    ├── verify_tokenizer.py    # トークナイザー仕様および特殊トークン ID 検証
    ├── verify_lite_set.py     # 埋め込み精度・完全オフライン実行スモーク検査
    ├── build_and_export.py    # マルチモデル対応 Wheel ビルド、FlatBuffers 変換、ONNX エクスポート
    ├── deploy_to_hf.py        # Hugging Face への埋め込みモデル自動デプロイ (マルチモデル対応)
    ├── deploy_reranker_to_hf.py # Hugging Face へのリランカー自動デプロイ
    ├── test_inference.py      # PyTorch 公式出力との数学的等価性検証
    ├── test_max_length.py     # 最大トークン長・クランプ・長さソートバッチング単体テスト
    ├── test_reranker_robustness.py # リランカーの境界値・頑健性自動テストスイート
    └── benchmark.py           # 推論レイテンシ・スループット測定スクリプト
```

---

## 性能評価要約

詳細な実測値・プロファイリング・分析については各レポートをご参照ください：
- 埋め込みモデル詳細: [docs/benchmark.md](docs/benchmark.md)
- リランカー詳細: [docs/reranker_benchmark.md](docs/reranker_benchmark.md)

### 1. 前処理トークナイザー単体性能 (10,000 件, CPU)
| トークナイザー実装 | 10,000件処理時間 | スループット | 1件あたり平均レイテンシ | 速度比 |
|---|---|---|---|---|
| **Hugging Face Fast Tokenizer** (Rustベース) | 455.03 ms | 21,976 sent/s | 45.50 µs | 1.00x (基準) |
| **SentencePiece Lite (本実装)** (C++20 Zero-copy) | **33.97 ms** | **294,395 sent/s** | **3.40 µs** | **約 13.4 倍 高速** |

### 2. End-to-End 推論性能とバッチサイズによる特性 (30m / CPU)
| バッチサイズ | PyTorch 2.14 CPU | RuriV3Lite (本実装) CPU | レイテンシ比 | 特性判定 |
|---|---|---|---|---|
| **Batch = 1 (単一クエリ)** | 5.90 ms | **2.98 ms** | **1.98x 高速** | 本実装優位（Pythonオーバーヘッド極小） |
| **Batch = 8** | 15.22 ms | **11.39 ms** | **1.34x 高速** | 本実装優位 |
| **Batch = 16** | 27.35 ms | **26.79 ms** | 1.02x (同等) | 性能交差点（Breakeven point） |
| **Batch = 64** | 93.97 ms | 124.08 ms | 0.76x (PyTorch優位) | 行列演算時間（GEMM）が支配的 |

> **アーキテクチャ上の選定指針**:
> - **WebAPI・検索・サーバーレス環境（Batch 1〜8）**: Python ディスパッチコストが小さく、インストール容量とコールドスタートを大幅に抑制できる本実装が適しています。
> - **オフライン一括バッチ処理（Batch 32〜64）**: Intel MKL 最適化カーネルを持つ PyTorch (LibTorch) がスループット面で約 1.25〜1.3 倍優位となります。

### 3. マルチモデル GPU (Colab Tesla T4) スループット・精度検証 (全6モデル)
Google Colab Tesla T4 (CC 7.5, VRAM 15GB) 実機における日英混在128文の End-to-End スループット（文/秒、括弧内は ms/文）および参照実装（`torch` + `sentence-transformers` FP32）とのコサイン類似度です。

| モデル | 次元 | lite GPU (b1) | lite GPU (b32) | 参照 torch GPU (b32) | GPU b32 速度比 | 参照との cos 一致度 (min) | GPU 既定精度ポリシー |
|---|---|---|---|---|---|---|---|
| **ruri-v3-30m** | 256 | 295.1 (3.39 ms) | **6,822.8 (0.15 ms)** | 2,661.9 (0.38 ms) | **2.6x 高速** | 1.000000 | FP16 (`CC >= 7.0`) |
| **ruri-v3-70m** | 384 | 251.8 (3.97 ms) | **3,657.4 (0.27 ms)** | 1,639.4 (0.61 ms) | **2.2x 高速** | 0.999999 | FP16 (`CC >= 7.0`) |
| **ruri-v3-130m** | 512 | 174.6 (5.73 ms) | **1,768.4 (0.57 ms)** | 744.7 (1.34 ms) | **2.4x 高速** | 0.999996 | FP16 (`CC >= 7.0`) |
| **ruri-v3-310m** | 768 | 141.0 (7.09 ms) | **851.3 (1.17 ms)** | 283.3 (3.53 ms) | **3.0x 高速** | 0.999993 | FP16 (`CC >= 7.0`) |
| **multilingual-e5-base** | 768 | 294.4 (3.40 ms) | **2,213.3 (0.45 ms)** | 776.6 (1.29 ms) | **2.9x 高速** | 0.999990 | FP16 (`CC >= 7.0`) |
| **embeddinggemma-2** | 768 | 63.1 (15.85 ms) | **729.3 (1.37 ms)** | 334.5 (2.99 ms) | **2.2x 高速** | **1.000000** (FP32) | **FP32 固定 (`gpu_precision=fp32`)** |

> **モデル別 GPU 精度ポリシー (`gpu_precision` / `allow_fp16`)**:
> `embeddinggemma-2` は活性値のダイナミックレンジが広く、T4 等の GPU で IEEE FP16 実行すると `cos = 0.870` まで劣化することが実機検証で確認されたため、`lite_config.json` で `"gpu_precision": "fp32"` (`"allow_fp16": false`) を設定しています。これにより、`LiteEmbedder` は CC 7.0 以上の GPU でも自動的に `model.onnx`（FP32）を選択し、`cos = 1.000000` の完全な精度を維持します。
>
> **モデル別 CPU 既定精度ポリシー (`cpu_precision`)**:
> Stage2 / Stage3 JMTEB 裏付け評価および第4〜5段の高解像度回帰評価（[docs/benchmark.md](docs/benchmark.md)）に基づき、`ruri-v3`（`70m` / `130m` / `310m`）は全 4 タスク（JSTS / `nlp_journal_title_abs` / JaQKet / JQaRA）で事前基準を充足したため `int8_wo_fp16` を CPU 既定として維持しています（サイズ `-69%〜-71%`、常駐 `VmRSS` `-49%〜-58%`）。`embeddinggemma-2` は `int8_wo_fp32` を CPU 既定として維持し、`multilingual-e5-base` は `Wo`（24ノード）に加えて FFN `intermediate.dense`（12ノード）を除外・FP16格納する `int8_wo_fp16`（計36ノード除外）で事前基準を全充足したため CPU 既定として採用しています（サイズ -69.1% / 常駐 VmRSS -57.6% の見返りが大きい一方、encode 速度比は約 1.035 倍・ΔRecall@10 は基準境界ちょうどの `-0.020` のため、メモリ余裕下で速度や厳密精度を重視する場合は `precision="fp32"` の明示指定も合理的です）。

### 4. パッケージ容量・メモリ消費量（実測値）
| 評価項目 | 従来の標準構成 (PyTorch + Transformers) | 本実装 (Zero-Torch 構成) | 削減率 |
|---|---|---|---|
| **Python ランタイム総容量 (CPU)** | 約 1,240 MB (~1.2 GB) | **約 100 MB** | **約 92% 削減** |
| **実行時常駐メモリ (30m RAM RSS)** | 980.6 MB | **324.1 MB** | **約 67% 削減** |
| **トークナイザー Wheel** | 約 10 MB (`sentencepiece`) | **約 587 KB** (`sentencepiece_lite`, `cp311-abi3` / `manylinux`) | **約 94% 削減** |
| **辞書バイナリ読み込み** | メモリパース展開あり | **4.57 MB (mmap ゼロコピー)** | **メモリ展開負荷ゼロ** |

---

## 埋め込みモデルの利用方法（Encode）

### 1. インストール

> **Python 3.11 / 3.12 / 3.13 / 3.14+ 共通対応**: `sentencepiece_lite` は CPython Stable ABI (`cp311-abi3` / `manylinux_2_28_x86_64`) でビルドされているため、Python 3.11 以降の汎用 Linux 環境であれば以下の単一 Wheel をそのまま利用できます。

```bash
# 事前ビルド済み abi3 Wheel と推論ランタイムの導入 (CPU)
uv pip install https://github.com/chottokun/embedding-sentencepiece-lite/releases/download/v0.1.1/sentencepiece_lite-0.1.1-cp311-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl \
               onnxruntime numpy huggingface_hub

# GPU 推論を行う場合 (CUDA)
uv pip install onnxruntime-gpu
```

### 2. 推論コード

汎用エイリアス `LiteEmbedder`（または `RuriV3Lite`）を使用します。`encode_query` / `encode_passages` を用いることで、モデル固有の接頭辞（Ruri の `検索クエリ: `、E5 の `query: `、Gemma 2 の `task: search result | query: ` 等）が自動的に適用されます。また、ダウンロード済みモデルディレクトリを指定することで**完全オフライン推論**が可能です。

```python
from ruri_v3_lite import LiteEmbedder
import numpy as np

# インスタンス化 (Hugging Face Hub または ローカル model_dir="." から読み込み)
# ハードウェア世代に応じて FP16 / FP32 を自動選択
model = LiteEmbedder(repo_id="Chottokun/ruri-v3-30m-lite")
# model = LiteEmbedder(model_dir="./dist_assets")  # 完全オフライン実行

queries = ["日本の首都はどこですか？"]
documents = [
    "日本の首都は東京都です。",
    "大阪は関西地方の主要都市です。"
]

# プレフィックスを自動適用して埋め込みベクトルを取得 (L2正規化済み)
q_emb = model.encode_query(queries)
d_emb = model.encode_passages(documents)

# コサイン類似度計算 (L2正規化済みの内積)
similarities = np.dot(q_emb, d_emb.T)[0]

print(f"クエリ vs 東京: {similarities[0]:.4f}")
print(f"クエリ vs 大阪: {similarities[1]:.4f}")
```

> **最大トークン長（8k 対応）と長さソートバッチング**:
> - デフォルトの最大長は `lite_config.json` の `max_seq_length` に従います（`ruri-v3` は **8192**、`multilingual-e5-base` は `512`、`embeddinggemma-2` は `2048` へ自動制限）。
> - 個別設定は **初期化時**（`LiteEmbedder(..., max_seq_length=2048)`）、**属性変更**（`model.max_seq_length = 1024`）、**呼び出し時**（`model.encode(..., max_length=512)`）の 3 通りに対応しています。
> - `batch_size` を超える入力ではトークン長降順にソートしてバッチ推論し、元の順序に復元して返すため、短文・長文混在時の過剰パディングや OOM を防ぎます。
>
> **任意: BM25 ハイブリッド検索 (`ruri_v3_hybrid_lite.py`)**:
> - 追加の任意依存として `uv pip install bm25s` を導入すると、`RuriV3HybridLite` による Dense + BM25 ハイブリッド検索が利用できます（`bm25s` は `index()` 呼び出し時に遅延 import されます）。

---

## リランカーの利用方法（Rerank）

検索システムや RAG の適合度を向上させる Cross-Encoder モデル [`Chottokun/ruri-v3-reranker-310m-lite`](https://huggingface.co/Chottokun/ruri-v3-reranker-310m-lite) です。

### 多段階モデルの選択肢

| `precision` 引数 | 実体サイズ | 配信サイズ (Gzip) | CPU レイテンシ (Top-10) | 順位一致度 | 特徴と用途 |
|---|---|---|---|---|---|
| `"auto"` (デフォルト) | - | - | - | - | GPU で FP16、CPU で INT8-Full を自動選択 |
| `"int8_full"` | 301 MB | 202 MB | 2,116 ms | 100% 一致 | **CPU推奨本流**: ダウンロード最小化・順位完全一致 |
| `"pruned_16l"` | 220 MB | 178 MB | 1,382 ms | Top-1 一致 | **低遅延用途**: 16層間引きによる 1.87倍速（Top-1維持） |
| `"int8"` | 526 MB | - | 2,072 ms | 微小差 | 線形層のみ 8bit 動的量子化 |
| `"fp16"` | 601 MB | - | (GPU専用) | 100% 一致 | Tensor Core GPU 最適化 |
| `"fp32"` | 1,202 MB | - | 2,589 ms | 基準 | FP32 フル精度モデル |

### クイックスタート

```python
from ruri_v3_reranker_lite import RuriV3RerankerLite

# モデルのロード (Hugging Face Hub から自動ダウンロード・透過展開)
reranker = RuriV3RerankerLite(
    repo_id="Chottokun/ruri-v3-reranker-310m-lite",
    precision="int8_full",  # または "pruned_16l"
    device="cpu"
)

query = "日本の首都はどこですか？"
documents = [
    "日本の首都は東京都です。政治・経済の中枢が集約されています。",
    "東京は日本の政治と文化の中心都市であり、多くの観光客が訪れます。",
    "大阪は関西地方の主要都市で、独自の食文化やお笑いで知られています。",
    "明日の天気は全国的に晴れのち曇りとなる見込みです。",
    "ピタゴラスの定理は直角三角形の斜辺の長さを計算するための幾何学の基本法則です。"
]

# 降順ソートされたリランキング結果を取得 (Top-3)
results = reranker.rerank(query, documents, top_k=3, normalize=True)

for rank, item in enumerate(results, start=1):
    print(f"Rank {rank}: Score={item['score']:.4f} (Index {item['index']}) -> {item['document']}")
```

> **実務における検索パイプライン設計（2段階検索）**:
> Cross-Encoder は計算量が $O(N)$ となるため、まず `ruri-v3-30m-lite`（Bi-Encoder 埋め込み）で大量の候補から **Top-20〜30 件** を数ミリ秒で絞り込み、その後に `ruri-v3-reranker-310m-lite` で精密リランキングを行うことで、レイテンシと精度のバランスが取れたシステムを構築できます。

> **最大トークン長（デフォルト 2k / 最大 8k）**:
> - `lite_config.json` の `default_max_length` / `max_seq_length` を読み込み、未指定時のデフォルトは **2048（2k）**、モデル上限は **8192（8k）** です。
> - **初期化時**（`RuriV3RerankerLite(..., max_length=4096)`）、**属性変更**（`reranker.max_length = 1024`）、**呼び出し時**（`reranker.rerank(..., max_length=8192)` / `reranker.score(..., max_length=512)`）の 3 通りで個別に設定できます。長文混在バッチも長さソートバッチングで安全に処理されます。

---

## Docker Compose による API サーバー起動

PyTorch / Transformers を含まない軽量 FastAPI サーバー（[`server/app.py`](server/app.py)）を Docker Compose で起動できます（ホスト側は `127.0.0.1:8000` にバインドされます）。

### 1. 起動コマンド

```bash
# CPU 版（デフォルト）
docker compose up -d --build

# GPU 版（NVIDIA Container Toolkit 環境）
docker compose --profile gpu up -d --build
```

### 2. 主な環境変数

| 変数名 | デフォルト値 | 説明 |
|---|---|---|
| `EMBED_REPO_ID` | `Chottokun/ruri-v3-30m-lite` | Embedding モデルの HF リポジトリ |
| `EMBED_PRECISION` | `auto` | `auto` / `fp32` / `fp16` / `int8_wo_fp16` / `int8_wo_fp32` / `int8_full` |
| `EMBED_MAX_SEQ_LENGTH` | (空 = モデル設定 `8192`) | Embedding 既定最大長の上書き |
| `RERANK_ENABLED` | `true` | Reranker をロードするかどうか |
| `RERANK_REPO_ID` | `Chottokun/ruri-v3-reranker-310m-lite` | Reranker モデルの HF リポジトリ |
| `RERANK_PRECISION` | `auto` | `auto` / `int8_full` / `pruned_16l` / `fp16` / `fp32` 等 |
| `RERANK_MAX_LENGTH` | (空 = 既定 `2048`) | Reranker 既定最大長の上書き |
| `DEVICE` | `cpu` (`gpu` プロファイルは `cuda`) | `auto` / `cpu` / `cuda` |
| `API_KEY` | (空 = 認証無効) | 設定時は `Authorization: Bearer <API_KEY>` を必須化 |
| `HF_TOKEN` | (空) | 限定公開モデル取得やレート制限緩和用トークン |

### 3. API リクエスト例

```bash
# ヘルスチェック
curl -s http://127.0.0.1:8000/health

# Embedding (OpenAI 互換 / max_length 個別指定可)
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["日本の首都はどこですか？"], "max_length": 8192}'

# Rerank
curl -s http://127.0.0.1:8000/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{"query": "日本の首都はどこですか？", "documents": ["大阪は関西の中心です。", "日本の首都は東京都です。"], "max_length": 2048}'
```

---

## 開発・検証・ビルド手順（開発者向け）

本リポジトリでの環境構築・操作は `uv` を使用します。

### 1. 仮想環境の準備
```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
```

### 2. トークナイザー仕様の検証
```bash
uv run python scripts/verify_tokenizer.py
```
> `<s>` (1), `</s>` (2), `<pad>` (3) の特殊トークン仕様および公式出力との一致を確認します。

### 3. 資産のビルドとエクスポート
PyTorch 2.14 以降の ONNX エクスポータが要求する `onnxscript` および `sentencepiece` を含めて実行します：
```bash
# ruri-v3 シリーズや multilingual-e5-base をビルド
uv run --with "torch" --with "transformers" --with "onnx" --with "onnxscript" --with "onnxconverter-common" --with "onnxruntime" --with "sentencepiece" --with "build" --with "huggingface_hub" python scripts/build_and_export.py --model 70m
uv run --with "torch" --with "transformers" --with "onnx" --with "onnxscript" --with "onnxconverter-common" --with "onnxruntime" --with "sentencepiece" --with "build" --with "huggingface_hub" python scripts/build_and_export.py --model e5-base

# embeddinggemma-2 をビルド (embedding_gemma2 対応の最新 transformers を使用)
uv run --with "git+https://github.com/huggingface/transformers.git" --with "torch" --with "onnx" --with "onnxscript" --with "onnxconverter-common" --with "onnxruntime" --with "sentencepiece" --with "build" --with "huggingface_hub" python scripts/build_and_export.py --model gemma2
```
> SentencePiece Lite の Wheel コンパイル、FlatBuffers 形式への変換、FP32/FP16 ONNX へのエクスポートを一括実行します。

### 4. 推論精度（FP32 / FP16・精度ポリシー）の検証・オフラインスモーク検査
```bash
# ruri-v3 シリーズの推論精度検証
uv run --with "torch" --with "transformers" --with "onnxruntime" --with "numpy" --with "huggingface_hub" python scripts/test_inference.py --model 70m

# 生成済み lite セットの4段階検査 (1.トークナイザ 2.FP32精度 3.FP16精度&GPU精度ポリシー 4.完全オフライン実行)
uv run --with "torch" --with "transformers" --with "sentence-transformers" --with "sentencepiece" python scripts/verify_lite_set.py --model-dir ./dist_assets/multilingual_e5_base --base-model intfloat/multilingual-e5-base
```
> PyTorch 公式モデル出力と本実装の出力（FP32 および FP16 経路・精度ポリシー）を照合するとともに、`HF_HUB_OFFLINE=1` での完全オフライン動作を確認します。

### 5. リランカーの頑健性テスト
```bash
uv run python scripts/test_reranker_robustness.py
```
> 空入力、超長文、特殊文字、バッチ境界値を含む全テスト項目を検証します。

### 6. Hugging Face へのデプロイ

設定用テンプレートから `.env` を作成します（Git 管理からは自動除外されます）：
```bash
cp .env.example .env
# .env を編集して HF_TOKEN="hf_xxx", 任意で HF_USERNAME="xxx" を設定
```

指定モデルをアップロードします：
```bash
# 埋め込みモデルのデプロイ (30m, 70m, 130m, 310m, e5-base, gemma2)
uv run python scripts/deploy_to_hf.py --model 70m
uv run python scripts/deploy_to_hf.py --model e5-base
uv run python scripts/deploy_to_hf.py --model gemma2 --out-root ~/lite_factory_outputs

# リランカーモデルのデプロイ
uv run python scripts/deploy_reranker_to_hf.py
```

---

## セキュリティと機微情報保護方針
- Hugging Face の書き込みトークン（`HF_TOKEN`）等の秘密情報はコード内に記述せず、環境変数経由でのみ受け取ります。
- 巨大なモデルバイナリ（`*.onnx`, `*.onnx.data`, `*.spm.fb`, `*.whl`）やキャッシュディレクトリは `.gitignore` により Git 管理から除外されています。
- GitHub Actions（[.github/workflows/ci.yml](.github/workflows/ci.yml)）にて、`cp311-abi3` Wheel ビルド・`abi3audit --strict`・Python 3.11〜3.13 マトリックス検証に加え、`pip-audit` / `bandit` / `cppcheck` / `gitleaks` による脆弱性・セキュリティスキャンを自動実行しています。
- バージョンタグ（`v*`）のプッシュ時には [.github/workflows/release.yml](.github/workflows/release.yml) により検証済み `cp311-abi3` Wheel と `SHA256SUMS.txt` が GitHub Releases へ自動公開されます。

---

## ライセンス・再配布条件 (Apache License 2.0)

本プロジェクトのソースコード、変換済みモデルバイナリ、および配布資材は、**Apache License, Version 2.0** に基づいて提供されます。ライセンスの写しは [LICENSE](LICENSE) ファイルに収録されています。

### 1. ベースモデル (Base Model)
- **モデル**: [`cl-nagoya/ruri-v3`](https://huggingface.co/collections/cl-nagoya/ruri-v3-67c006886e0621255e7fcb99) (`30m`, `70m`, `130m`, `310m`, `reranker-310m`)
- **開発元**: 名古屋大学 自然言語処理研究室 (Nagoya University, cl-nagoya)
- **原著作者**: 塚越 隼人 (Hayato Tsukagoshi), 笹野 遼平 (Ryohei Sasano)
- **ライセンス**: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- **改変内容**:
  - 公式 Safetensors 重みから ONNX (FP32, FP16, INT8, Pruned) 形式への変換・エクスポート
  - 公式 SentencePiece 辞書を SentencePiece Lite 用 FlatBuffers バイナリ (`.spm.fb`) に変換
  - PyTorch / Transformers 非依存の推論ラッパー (`ruri_v3_lite.py`, `ruri_v3_reranker_lite.py`) の新規実装

### 2. 多言語・他アーキテクチャモデル (multilingual-e5 / embeddinggemma)
- **multilingual-e5-base**:
  - **開発元**: Microsoft Corporation
  - **ライセンス**: [MIT License](https://opensource.org/licenses/MIT) (Copyright (c) Microsoft Corporation)
  - **改変内容**: ONNX (FP32/FP16) 変換、SentencePiece ネイティブ ID 空間への埋め込み置換および `position_ids` 明示計算グラフの焼き込み
- **embeddinggemma-2**:
  - **開発元**: Google LLC
  - **ライセンス**: [Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0) (Copyright 2025 Google LLC)
  - **改変内容**: テキスト塔 (`language_model`) の抽出、ONNX (FP32/FP16) 変換、FlatBuffers 化

### 3. トークナイザーコア (SentencePiece Lite)
- **ライブラリ**: [Google SentencePiece Lite](https://google.github.io/sentencepiece/lite/)
- **リポジトリ**: [github.com/google/sentencepiece](https://github.com/google/sentencepiece)
- **権利表記**: Copyright 2018 Google LLC
- **ライセンス**: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

### 3. 引用 (Citations)

#### Ruri (埋め込み・リランカーモデル)
```bibtex
@misc{Ruri,
  title={{Ruri: Japanese General Text Embeddings}}, 
  author={Hayato Tsukagoshi and Ryohei Sasano},
  year={2024},
  eprint={2409.07737},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2409.07737}, 
}
```

#### SentencePiece (トークナイザー)
```bibtex
@inproceedings{kudo-richardson-2018-sentencepiece,
  title = "{S}entence{P}iece: A simple and language independent subword tokenizer and detokenizer for {N}eural {T}ext {P}rocessing",
  author = "Kudo, Taku and Richardson, John",
  booktitle = "Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing: System Demonstrations",
  month = nov,
  year = "2018",
  address = "Brussels, Belgium",
  publisher = "Association for Computational Linguistics",
  url = "https://aclanthology.org/D18-2012",
  doi = "10.18653/v1/D18-2012",
  pages = "66--71",
}
```
