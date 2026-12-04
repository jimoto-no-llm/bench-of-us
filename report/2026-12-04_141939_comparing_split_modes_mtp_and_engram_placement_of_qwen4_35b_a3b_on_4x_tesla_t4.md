# Tesla T4 4 枚で Qwen4-35B-A3B の split-mode・MTP・engram 配置を比較

- **作成者**: MG8853
- **作成日**: 2026-12-04

## 概要

Qwen4-35B-A3B（メイン ~35B / active ~3.8B の MoE、Per-Layer N-gram Embedding（engram）~20.5B を含む総 ~56B、MTP head 内蔵、1M コンテキスト）を Tesla T4 × 4（15 GB / 枚）で計測した。モデルは Unsloth Dynamic v3.1 の **UD-Q4_K_XL**（本体 24.7 GB + engram 11.5 GB = 36.2 GB、MTP head は本体 GGUF に内蔵）。llama-split-bench で 262k コンテキストまで layer / tensor 分割・MTP あり / なし・engram（`per_layer_token_embd`）GPU 載せ / CPU 載せを比較した。vLLM・SGLang・TokenSpeed も試したが、いずれも T4 では動作せず（下記「推論エンジン試行」）、llama.cpp が唯一の実行エンジンだった。decode は tensor 分割 + MTP で **65.4 t/s（32k）〜 37.1 t/s（258k）**。MTP は decode を layer で最大 3.2 倍 / tensor で最大 2.0 倍加速する一方、prefill は MTP 有効化で 1.2〜1.4 倍遅くなる。

## ハードウェア

| 項目 | 内容 |
|------|------|
| コンピュータ / マザーボード | HPE ProLiant DL380 Gen10 |
| GPU | Tesla T4 × 4（VRAM 15 GB / 枚、compute capability 7.5） |
| GPU 接続 | 全枚 PCIe 3.0 x16（current = max）。NVLink なし |
| CPU | Intel Xeon Gold 6254 × 2（18 コア / 36 スレッド × 2、オフラインコアがあり `nproc` = 36） |
| メモリ | 232 GiB |

## ソフトウェア環境

| 項目 | 内容 |
|------|------|
| OS | Ubuntu 26.04.1 LTS（Proxmox VE ホストの pve カーネル上の LXC コンテナ） |
| GPU ドライバ | NVIDIA Open Kernel Module 620.85.02（ホスト側）。計測当日までカーネルモジュール 595.91.07 とユーザスペース 615.71.09 の不一致で `nvidia-smi` が死んでいたが、620.85.02 への統一で NVML・温度 / 電力サンプラ・外部プロセスガードが復活した |
| llama.cpp | commit 59b7165（タグ b12973）を CUDA 13.2 でビルド。1.1.0-dev (build 1) |

## ベンチマーク

### 条件

| 項目 | 内容 |
|------|------|
| ツール | llama-split-bench commit 7af72d4 |
| モデル | unsloth/Qwen4-35B-A3B-GGUF **UD-Q4_K_XL**（本体 24.7 GB + engram 11.5 GB = 36.2 GB、MTP head 内蔵） |
| 測定モード | layer / tensor（4 GPU）× MTP あり / なし × engram GPU / CPU。単一 GPU は 15 GB に 36.2 GB が載らないため対象外 |
| ctx / stages | 262144 / 0,32000,64000,128000,196000,258000 |
| KV キャッシュ | q8_0 / q8_0 |
| 投機的デコード | `--spec-type draft-mtp --spec-draft-n-max 2`（内蔵 MTP head）。比較 run ではなし |

### 結果（MTP あり・engram GPU 載せ）

![結果](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/mtp-262k/split-bench-ja.png)

ladder（depth ごとの prefill / decode、t/s）。先頭 stage（depth 11）の prefill は 11 トークンプロンプトによる artifact のため省略:

| depth | layer prefill | layer decode | tensor prefill | tensor decode |
|--------|--------------|--------------|----------------|---------------|
| 32,093 | 1,132.7 | 36.63 | 964.6 | 65.39 |
| 64,806 | 807.2 | 34.97 | 714.3 | 58.67 |
| 128,788 | 557.6 | 30.29 | 500.9 | 49.61 |
| 196,429 | 376.6 | 22.67 | 351.2 | 42.00 |
| 259,601 | 293.2 | 20.90 | 271.7 | 37.13 |

decode は **tensor 分割が全深度で layer の 1.6〜1.9 倍**。prefill は layer がやや速い。

depth 0（新規プロンプト）の prefill。`pp0` 計測では目標プロンプト長に対して実測 `prompt_n` が多少ずれるため、目標と実測を併記する:

| 目標 prompt_n | 実測 prompt_n | layer | tensor |
|----------------|----------------|-------|--------|
| 512 | 512 | 561.4 | 701.4 |
| 2,048 | 1,978 | 1,132.8 | 975.9 |
| 8,192 | 8,077 | 1,348.4 | 1,093.8 |

| depth | layer MTP あり | layer MTP なし | 倍率 | tensor MTP あり | tensor MTP なし | 倍率 |
|--------|---------------|----------------|------|------------------|------------------|------|
| 32,093 | 36.63 | 20.17 | 1.82 | 65.39 | 45.79 | 1.43 |
| 64,806 | 34.97 | 15.49 | 2.26 | 58.67 | 38.31 | 1.53 |
| 128,788 | 30.29 | 10.67 | 2.84 | 49.61 | 29.08 | 1.71 |
| 196,429 | 22.67 | 7.97 | 2.84 | 42.00 | 22.74 | 1.85 |
| 259,601 | 20.90 | 6.62 | 3.16 | 37.13 | 18.94 | 1.96 |

MTP の prefill コスト（MTP あり / なし、t/s）:

| depth | layer あり | layer なし | tensor あり | tensor なし |
|--------|-----------|-----------|--------------|--------------|
| 32,093 | 1,132.7 | 1,636.3 | 964.6 | 1,144.1 |
| 259,601 | 293.2 | 453.0 | 271.7 | 306.0 |

depth 0 の pp8192 でも MTP なしの 1,738.0 t/s に対し MTP ありは 1,348.4 t/s（1.29 倍遅い）。

### engram（per_layer_token_embd）の配置比較（MTP あり・t/s）

engram 11.5 GB を全 GPU に載せる（既定）か CPU に置くかの比較:

| depth 32,093 | layer GPU | layer CPU | tensor GPU | tensor CPU |
|--------------|-----------|-----------|------------|------------|
| prefill | 1,132.7 | 807.8 | 964.6 | 963.8 |
| decode | 36.63 | 37.89 | 65.39 | 65.60 |

| depth 259,601 | layer GPU | layer CPU | tensor GPU | tensor CPU |
|----------------|-----------|-----------|------------|------------|
| decode | 20.90 | 21.12 | 37.13 | 37.10 |

engram を CPU に置くと **layer の prefill が 1.4 倍遅くなる**（32k: 1,132.7 → 807.8）。decode にはほぼ影響しない。VRAM に余裕がある（本構成は 4 枚で 9.5〜10.1 GB / 枚使用）なら全 GPU 載せが正解。

### 推論エンジン試行

同じマシンで vLLM・SGLang・TokenSpeed を試したが、いずれも Qwen4-35B-A3B を T4 で動かせなかった:

| エンジン | 結果 |
|----------|------|
| llama.cpp 59b7165 | **動作**（本計測）。内蔵 MTP head は `--spec-type draft-mtp` で利用可 |
| vLLM 0.34.0（stable 最新、Python 3.14 / torch 2.14.0+cu130 で導入・import OK） | 不可。Qwen4 アーキテクチャが `vllm/model_executor/models/` に未実装（qwen3_5 まで）。加えて Qwen4-35B-A3B の公開チェックポイントは BF16（113 GB、VRAM 超過）/ FP8（sm75 非対応）/ NVFP4（sm100 専用）のみで、T4 対応の AWQ / GPTQ int4 版が HF 全検索で 0 件 |
| SGLang | 不可。main に `qwen4_moe.py` が未実装（HTTP 404） |
| TokenSpeed 0.1.1.post20261204（nightly、Python 3.13 venv で導入・`tokenspeed env` は T4 × 4 を認識） | 不可。`--model` は HF repo 形式のみで GGUF を受け付けず、公式 recipe は「single NVIDIA **Blackwell or Hopper** GPU」＋ NVFP4 KV cache 前提。Turing は対象外 |

llama.cpp 以外のエンジンは Qwen4 の day-0 対応謳い文句に対し、stable / main にはまだ Qwen4 実装が届いておらず、T4（sm75）で載る量子化フォーマットも存在しない。現状、Qwen4-35B-A3B をローカル T4 で動かす現実解は llama.cpp 一択。

### 所感

- **decode は tensor 分割 + MTP が最速**。32k で 65.4 t/s、258k でも 37.1 t/s。layer 分割は VRAM 均等割りでは decode がどうしても遅く、tensor 分割が全深度で 1.6〜1.9 倍速い（過去レポートの 27B dense / 30B-A3B MoE と同じ傾向）。
- **内蔵 MTP head は llama.cpp でそのまま使える**。`--spec-type draft-mtp --spec-draft-n-max 2` で draft acceptance は全体 0.741（4,397 / 5,934、平均 draft 長 2.67 トークン / サイクル）と高く、decode は layer で最大 3.2 倍 / tensor で最大 2.0 倍加速した。depth が深いほど加速率が上がる。
- ただし **prefill は MTP 有効化で 1.2〜1.4 倍遅くなる**（draft head がメモリ帯域と計算を消費するため）。長文一括処理など prefill 主導のワークロードでは `SPEC_ARGS` を空にして MTP を切るのが良い。
- 実プロンプト（約 100 文字の短文、depth ≈ 0）の decode は MTP あり 51.4〜57.0 t/s（採択率 0.385〜0.464 に低下）対 MTP なし 57.6〜57.8 t/s でほぼ同等。短文チャットでは MTP の利益は小さい。
- **engram は GPU 載せ一択**。layer の prefill が 1.4 倍速くなり、decode は配置差ほぼ無し。4 枚で 9.5〜10.1 GB / 枚と余裕がある。
- 従来 KV キャッシュを持つのは QSA（疎注意）層のみで、KV q8_0 のまま 258k コンテキストまで問題なく計測できた。1M コンテキスト対応モデルを 15 GB のカード 4 枚（合計 60 GB）で 258k まで伸ばせるのはこのハイブリッド構造の恩恵が大きい。
- MTP なしと MTP ありを比較した初回 run（`qwen4-35b-q4-nomtp-262k`）は `SPEC_ARGS` の環境変数上書きが効かず（`${SPEC_ARGS:-default}` は空文字列をデフォルト扱いする）、MTP ありのまま回ってしまったため、本レポートの MTP なし値は `bench.local.conf` で `SPEC_ARGS=""` を有効化した別 run（`qwen4-35b-q4-nomtp2-262k`）の値である。

## 添付

- [MTP あり run の run-info.json](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/mtp-262k/run-info.json)
- [MTP あり run の結果（layer / tensor、pp0、実プロンプト）](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/mtp-262k/results-layer.json)（`results-tensor.json`・`results-*-pp0.json`・`results-real.json` 同梱）
- [MTP あり run の図（英語版）](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/mtp-262k/split-bench-en.png)
- [MTP なし run の run-info.json](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/nomtp2-262k/run-info.json) と [図](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/nomtp2-262k/split-bench-ja.png)
- [engram CPU run の結果](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/engram-cpu/results-layer.json)（図は single モード起動失敗のため未生成）
- [サーバ起動引数（MTP あり layer）](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/mtp-262k/argv-layer.txt)