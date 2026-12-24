# Tesla T4 4 枚で Muse-Glimmer-1.5-30B の DFlash-2 投機デコードと Strata (strata-glimmer) を比較

- **作成者**: MG8853
- **作成日**: 2026-12-23

## 概要

Meta の **Muse Glimmer 1.5 30B**（dense 29.6B + ViT-G/14 perception encoder、52 層のうち 39 層が sliding window 2048 / 13 層が full attention という hybrid SWA 構成、1M+ コンテキスト、DFlash-2 drafter 併売）を Tesla T4 × 4 で計測した。モデルは公式 GGUF の **INT4-Q4_K**（14.61 GiB、sha256 は Strata 側ピンと一致）+ 公式 **DFlash-2 drafter**（INT4-Q4_K、1.75 GiB）。llama.cpp は Muse Glimmer 1.5 対応が入った最新 master、Strata は v0.2.38 で新設された専用エンジン **strata-glimmer 0.1.90**（最大 2 GPU）で比較した。

結果の要約:

- **実用最速の decode は llama.cpp の tensor 分割（spec なし）**: 実測深度 29.2k で 31.7 t/s、257.6k でも 26.1 t/s。実プロンプト（日本語 3 種）でも 33.2 t/s とほぼ落ちない。
- **DFlash-2 は合成テキストでは強いが実テキストで崩壊する**: 反復 filler では採択率 0.96〜0.99 で layer 分割の decode を最大 6.5 倍加速（47.5〜66.2 t/s）したが、実プロンプトでは採択率が **5.9〜7%** に落ちて decode は 8.0〜8.7 t/s（spec なしの layer よりも遅い）。temperature 0 でも 13.7% しか出ず、llama.cpp の day-0 DFlash 実装はこのモデルでは実用に耐えない。
- **DFlash の draft 窓を詰めても駄目**: n-max 2〜15 と p-min を掃っても、実プロンプトでは spec なし layer（10.6 t/s）を 1 度も上回らず（最良 n-max 15 で 10.1 t/s）。drafter 自体の forward コストが低採択率を回収できない。
- **tensor 分割 + DFlash は起動時に GGML_ASSERT で死ぬ**（upstream issue #28777、open。DFlash2 の candidate-selector 部分グラフが tensor parallel の per-row op で axis-0 split に遭遇する）。
- prefill は layer 分割が最速（実測 29.2k: 895.7 t/s、257.6k: 470.2 t/s）。
- **Strata strata-glimmer 0.1.90 は `--gpus 2` まで**。2 枚 layer 分割 + DFlash で decode 6.5 t/s（実測 29,356）、prefill は深度とともに 110.8 → 32.9 t/s に崩壊。`--no-tc16` / `--fast-exp2` / `--host-selector 0` / `--prefill-chunk` いずれでも回復せず、Turing sm_75 では llama.cpp に全面で劣後。**同一ワークロード（llama-split-bench の連番 filler＋継続タスク）・同一実測深度・同一 2 枚の llama.cpp とは decode 6.5 対 88.7 t/s（DFlash あり・13.6 倍差）、prefill 110.8 対 414.8 t/s（3.7 倍差）**。llama.cpp 側 drafter の採択率はこの filler で 0.987、strata 側は 0.15 前後。
- **layer 分割は「2 枚のほうが 4 枚より速い」**（depth 0 で 14.7 vs 10.5 t/s）。layer 分割 decode の総読みバイトは GPU 数で変わらず、GPU 境界あたりのオーバーヘッドが差として出る。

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
| GPU ドライバ | NVIDIA Open Kernel Module 620.85.02（ホスト側） |
| llama.cpp | commit de66854（1.2.0-dev build 1200）を CUDA 13.2 でビルド。`-DCMAKE_CUDA_ARCHITECTURES=75`、`-DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1"`。Muse Glimmer 1.5 本体対応は #35153、chat parser は #35283、DFlash 関連は #35189 / #35226 を含む |
| Strata | v0.2.38（commit dcdffb05）ソースビルド。専用エンジン `strata-glimmer 0.1.90` を `engine/src/glimmer` の standalone ビルドで `-DCMAKE_CUDA_ARCHITECTURES=75` 付きでコンパイル。Terminal の serve（`serve/server.py`）経由で起動 |

## モデル

| 項目 | 内容 |
|------|------|
| リポジトリ | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)（[Muse Glimmer 1.5 コレクション](https://huggingface.co/collections/meta-models/muse-glimmer-15)） |
| 本体 | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（15,686,273,440 バイト = 14.61 GiB。QAD INT4 の group size 256 スケールを Q4_K の 32 要素ブロックに複製して保持。sha256 `ded20b3b…addeb91` は Strata v0.2.38 のピンと一致） |
| drafter | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（1,883,980,192 バイト = 1.75 GiB。arch `dflash`、block_count 5、block_size 16、target_layers = [2, 14, 26, 38, 50]、context_length 1,048,576） |
| mmproj | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`（1.55 GiB）。**本計測では未使用**（テキストのみ） |
| 量子化の選択肢 | llama.cpp の公式レシピがあるのは Meta INT4-Q4_K のみ。Strata のカタログは ISTA-DASLab GSQ-RCO IQ2_XS〜IQ3_S（10.2〜12.5 GiB）と Unsloth 各種（NVFP4 / UD-Q4_K_XL / Q8_0 / BF16）にも対応するが、**llama.cpp と同一ファイルで比較するため Meta INT4-Q4_K に統一した** |

## ベンチマーク

### 条件

| 項目 | 内容 |
|------|------|
| ツール | llama-split-bench commit 7af72d4 |
| モデル | Muse-Glimmer-1.5-30B INT4-Q4_K（14.61 GiB）＋ DFlash-2 drafter（1.75 GiB、DFlash run のみ） |
| 測定モード | layer / tensor（4 GPU）。単一 GPU は 15 GB に 14.61 GiB + KV が載らないため対象外 |
| ctx / stages | 262144 / 0,32000,64000,128000,196000,258000 |
| KV キャッシュ | ビルド既定（f16）。13 層の full attention 層のみ深度に比例して増え、39 層の SWA 層は window 2048 で頭打ち（258k で全体 ~3.5 GiB） |
| 投機的デコード | `--model-draft <dflash.gguf> --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999`（公式レシピ）。比較 run ではなし。drafter への target feature 供給は `LLAMA_DFLASH_DEV=0` で host copy 経由に統一 |
| Strata | `strata-glimmer --gpus 2 --ctx 262144 --parallel 1 --prefill-chunk 1024 --serve`（`--draft` で DFlash-2、`--draft-k` は既定 15、KV は auto）。GPU 0/1 の 2 枚。llama-split-bench と同一プロトコルの filler ラダー＋実プロンプト 3 種を `muse_ladder.py` で再現 |
| 2 枚構成 run | llama.cpp を `DEVICES=CUDA0,CUDA1`（GPU 0/1）に限定して layer / tensor を spec なしで再計測。Strata（最大 2 GPU）との同一枚数比較用 |

### 結果（llama.cpp、spec なし）

![結果](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-262k/split-bench-ja.png)

ladder（depth ごとの prefill / decode、t/s）。depth は各 run の `results-*.json` から転記した実測値（`effective_depth` = cache_n + prompt_n）。先頭 stage（depth 11）の prefill は 11 トークンプロンプトによる artifact のため省略:

| depth | layer prefill | layer decode | tensor prefill | tensor decode |
|--------|--------------|--------------|----------------|---------------|
| 29,184 | 895.7 | 10.19 | 683.4 | 31.73 |
| 64,867 | 836.6 | 9.82 | 578.2 | 30.92 |
| 128,715 | 717.8 | 9.18 | 457.0 | 29.18 |
| 196,380 | 570.5 | 8.61 | 348.2 | 27.60 |
| 257,591 | 470.2 | 8.14 | 278.5 | 26.14 |

- decode は **tensor 分割が全深度で layer の 3.1〜3.2 倍**。dense 30B を 4 枚で載せる場合、1 トークンあたりの重み読み 14.6 GiB を 4 枚で並列に読める tensor が有利で、layer は各カードが担当層を直列に読むため 15.7 GB / 320 GB/s ≒ 20 t/s の理論壁がある（実測はその半分）。
- prefill は layer が速い（Qwen4-35B-A3B のときと同じ傾向）。

depth 0（新規プロンプト）の prefill:

| 目標 prompt_n | 実測 prompt_n | layer | tensor |
|----------------|----------------|-------|--------|
| 512 | 495 | 250.8 | 670.4 |
| 2,048 | 1,888 | 443.1 | 697.9 |
| 8,192 | 7,406 | 784.9 | 727.7 |

実プロンプト（日本語 3 種、1200 トークン生成、temp 0.7 / top_p 0.9）の decode。**参考モード（tensor）**:

| prompt | prompt_n | decode t/s |
|--------|----------|-----------|
| design | 74 | 33.21 |
| review | 65 | 33.23 |
| qa | 67 | 33.28 |

ladder の合成 decode（26〜33 t/s）と実プロンプト（33.2 t/s）がほぼ一致しており、このモデルの decode は depth 0〜258k でほぼ減衰しない（SWA が KV 読みを抑えるため）。

### 結果（llama.cpp、layer 4 枚 + DFlash-2）

![結果](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-dflash-layer-262k/split-bench-ja.png)

| depth | prefill | decode（filler、採択率込み） | draft accept rate |
|--------|------:|------:|------:|
| 29,184 | 498.9 | 66.18 | 0.987 |
| 64,867 | 459.7 | 60.80 | 0.987 |
| 128,715 | 394.7 | 54.35 | 0.987 |
| 196,380 | 325.3 | 50.04 | 0.987 |
| 257,591 | 275.2 | 47.51 | 0.975 |

- 合成 filler では採択率 0.96〜0.99 で、spec なし layer（10.2 t/s @29k）の **最大 6.5 倍**、spec なし tensor（31.7 t/s @29k）の **2.1 倍** に達する。
- depth 0 の decode は 62.9 t/s（1000 トークン、採択率 0.964）。
- しかし **実プロンプトでは採択率が崩落する**:

| prompt | decode t/s | accept rate | 生成 / 提案比 |
|--------|------:|------:|------:|
| design | 8.07 | 0.059 | 0.126 |
| review | 8.70 | 0.070 | 0.137 |
| qa | 7.95 | 0.059 | 0.125 |

生成 / 提案比 = 生成トークン数（1,200）÷ 提案トークン数（`draft_n`）。検証サイクル当たりの生成量ではない。

  spec なし tensor（33.2 t/s）の **1/4 以下**、spec なし layer（10.5 t/s @depth 0）よりも遅い。chat template 経由（`--jinja` + `/v1/chat/completions`）でも採択率 11.8%、temperature 0 でも 13.7% と大差なく、サンプリング設定の問題ではない。drafter の target feature 供給経路（device buffer / host copy、`LLAMA_DFLASH_DEV`）を切り替えても採択率は不変だった。llama.cpp の draft-dflash2 実装とこの drafter の組み合わせは、反復テキスト以外でほとんど当てられない。
- prefill へのペナルティ: drafter もプロンプトを処理するため、pp8192 は spec なし layer 784.9 t/s → DFlash あり 520.3 t/s（1.5 倍遅）。

#### DFlash-2 の draft 窓チューニング（実プロンプト、layer 4 枚）

実プロンプトでの採択率崩落に対して、draft 窓（`--spec-draft-n-max`）と確率閾値（`--spec-draft-p-min`）を変えて design プロンプト（74 トークン）・400 トークン生成で掃いた:

| 構成 | decode t/s | accept rate | 備考 |
|------|------:|------:|------|
| spec なし（layer） | **10.62** | — | 比較基準 |
| n-max 15（既定） | 10.12 | 0.092（229/2,497） | 窓を最大にしても spec なしに届かない |
| n-max 8 | 7.72 | 0.097（174/1,791） | |
| n-max 4 | 7.34 | 0.231（191/827） | |
| n-max 2 | 9.56 | 0.368（169/459） | |
| n-max 4 + p-min 0.3 | 9.05 | 0.362（198/547） | |

- 突詰めしても **spec なし layer（10.6 t/s）を 1 度も上回らない**。drafter 自体の forward（2.8B、4 枚に layer 分割）がサイクルごとの固定コストとして効き、低採択率では回収できない。
- したがって llama.cpp でこのモデルを実用速度で回すなら **DFlash を無効化するのが正解**。

### tensor 分割 + DFlash-2 は起動しない

`--split-mode tensor` で DFlash drafter を付けると、サーバ起動時の warm-up decode で次の assert で abort する（drafter を `--spec-draft-device CUDA0` で単一 GPU に置いても同じ。`LLAMA_DFLASH_DEV=0` でも同じ）:

```
ggml/src/ggml-backend-meta.cpp:587: GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0) failed
```

upstream issue [#28777](https://github.com/ggml-org/llama.cpp/issues/28777)（2026-09 から open）そのもので、DFlash2 の candidate-selector 部分グラフが tensor parallel の per-row op と衝突する。回避策は見つからなかった。**llama.cpp で DFlash を使う場合は layer 分割一択**で、速い tensor 分割 decode とは併用できない。

### Strata（strata-glimmer 0.1.90）での計測

v0.2.38 で Meta Muse-Glimmer 1.5 30B が正式サポートされ、GGUF を直接読む専用エンジン `strata-glimmer` が同梱された。Qwen4-35B-A3B のときのような pack 変換は不要で、Terminal のカタログ照合も通る（`terminal/data/glimmer-sources.json` が released）。

1. エンジンをソースビルド（既定の `CMAKE_CUDA_ARCHITECTURES` は "75;80;86;89;90;120a;121a" で sm_75 を含むが、T4 向けに 75 のみを明示）:

```sh
cd ~/Strata   # v0.2.38 (dcdffb05)
cmake -S engine/src/glimmer -B build-glimmer -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-glimmer --target strata-glimmer -j 30
# → strata-glimmer 0.1.90 (muse-glimmer)
```

2. run config を手書きし、`serve/server.py` から起動（engine への引数は config の `args` がそのまま渡り、tokenizer は初回に `strata-glimmer --export-tokenizer` で自動生成される）:

```json
{ "model_name": "muse-glimmer-1.5-30b-int4-q4_k-strata", "arch": "muse-glimmer",
  "exe": "~/Strata/build-glimmer/strata-glimmer",
  "args": ["--model", "~/models/muse-glimmer-1.5/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
           "--draft", "~/models/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
           "--gpus", "2", "--ctx", "262144", "--parallel", "1",
           "--prefill-chunk", "1024", "--serve"],
  "env": {"CUDA_VISIBLE_DEVICES": "0,1"},
  "sampling": {"temperature": 0.7, "top_p": 0.9} }
```

エンジンの制約（`engine/src/glimmer` のコードから確認）:

- `--gpus` は **1 か 2 のみ**（`glimmer_engine.cu` が `strata-glimmer supports --gpus 1 or 2` をハードチェック）。4 枚構成では 2 枚しか使えない
- `--parallel > 1`（連続バッチング）は `--gpus 1` 専用。2 枚時はスロット 1
- 2 枚時は layer 境界で分割（`--split-layer` 0 = auto byte-balanced cut）、lm head と drafter は tail 側デバイス（GPU 1）
- 既定 `--draft-k 15`（DFlash-2 の draft 提案数）、`--cpu-ffn auto` は 15 GB カードでは 0（全 FFN を GPU 載せ）、`--prefill-fp8 auto` は sm_75 では無効（FP8 prefill は SM89/120/121 のみ）

チューニングの試行: `--host-selector 0`（DFlash の候補セレクタを GPU 載せ）は depth 0 の decode を 20.2 → 10.6 t/s に**悪化**させたため auto（16 GiB 以下は host）のまま採用。`--prefill-chunk 1024` は prefill に有意差なし（d0-8192: 174.3 vs 174.2 t/s）。さらに `--no-tc16` と `--fast-exp2`（単体と併用）を depth 0 / 32k で掃いたが、**いずれも有意差なし**（d0-decode: prefill 202.4〜213.3 t/s・decode 11.1〜11.2 t/s、32k-fresh: prefill 105.1〜105.7 t/s・decode 9.6〜9.7 t/s。既定構成と同一）— prefill の深度崩壊は sm_75 経路固有の問題で、採れるフラグでは回復しない。

#### 結果（--gpus 2、layer 分割、DFlash-2 あり）

**llama-split-bench と同一ワークロードでの再計測**（連番 filler「Sequence N: …」＋「次の 100 行を同じ様式で継続」指示、temperature 0.0、生成 1,000 トークン / stage・cache_prompt あり、llama.cpp 側の実測深度に対応する文字数を投入）。depth はエンジン報告 `prompt_n`（連番 filler は反復ブロックが同一でないため重複排除が働かず、llama.cpp のトークン化と一致することを全段で確認）:

| depth | prefill t/s | decode t/s | draft 提案数 | draft 採択率 |
|--------|------:|------:|------:|------:|
| 152（depth 0） | 89.3 | 9.9 ※ | 1,620 | 0.19 |
| 29,356 | 110.8 | 6.5 | 4,794 | 0.15 |
| 65,517 | 73.9 | 5.6 | 4,388 | 0.17 |
| 129,283 | 46.1 | 3.2 | 5,032 | 0.17 |
| 196,686 | 32.9 | 2.9 | 4,785 | 0.15 |
| 257,591 相当 | 打ち切り | 打ち切り | — | fill に 1 時間以上要するため |

※ depth 0 は 393 トークン生成で EOS（muse エンジンは `ignore_eos` を解釈しないため、llama.cpp 側の 1,000 トークン強制生成と条件が揃わない点に注意）。

- **prefill は深度とともに 110.8 → 32.9 t/s に崩壊**（別 filler の初期ラダーでも同じ傾向: 107 → 57.6）。同一 2 枚の llama.cpp（layer 510.2 / tensor 487.8 t/s @29,184）と比べ **4.4〜4.6 倍遅い**（4 枚比では 6.2〜8.1 倍）。
- **decode も深度とともに 6.5 → 2.9 t/s に劣化**（llama.cpp tensor spec なし 2 枚: 16.9 t/s とほぼ減衰なし）。同一ワークロード・同一深度・同一 2 枚での DFlash あり decode は **strata 6.5 t/s に対し llama.cpp layer+DFlash 88.7 t/s（13.6 倍）**— llama.cpp 側はこの filler で採択率 0.987 を出し、strata 側は 0.15 前後で、drafter 実装の差がそのまま速度差になっている。無ドラフト同士でも 9.6〜11 t/s 対 16.9 t/s（1.6〜1.8 倍差）。
- draft 提案数の勘定はエンジン固有（1,000 トークン生成に対し提案 4,400〜5,000。llama.cpp は同一生成に対し 947）で直接比較できないため、decode t/s を比較量とする。

**比較に使った llama.cpp 側 2 枚 layer＋DFlash の単点計測**（`measure_ladder.py --stages 0,29184 --n-predict 1000 --ratio-init 4.72`、layer 分割 2 枚、`--spec-type draft-dflash --spec-draft-n-max 15`）: depth 29,216 で prefill 414.8 t/s / decode **88.74 t/s** / 採択率 0.987（935/947）。4 枚 layer＋DFlash（66.18 t/s @29,184）より高速で、GPU 境界が減るほど DFlash の verify が効く傾向と整合する。

**参考: 初期ラダー（独自 filler「Consider…」＋単発応答タスク、生成 200 トークン）** — ワークロードが llama-split-bench と異なるためエンジン間比較には使えない（strata 単体の深度挙動の参考として残す）:

| depth（報告 prompt_n） | prefill t/s | decode t/s | 備考 |
|--------|------:|------:|------|
| 643（d0-decode） | 189.3 | 20.2 | 200 トークン生成 |
| 31,782 | 107.1 | 15.6 | |
| 63,432 | 57.6 | 11.5 | |
| 128k 以降 | 中断 | 中断 | fill に 1 時間以上要するため打ち切り |

#### 実プロンプト（DFlash-2 あり / なし）

| prompt | DFlash あり decode | DFlash なし decode | drafter 採択率（あり） |
|--------|------:|------:|------:|
| design | 6.7 | 11.0 | 0.121（767/6,356） |
| review | 5.1 | — | 0.073（622/8,576） |
| qa | 5.6 | — | 0.088（677/7,727） |

- **DFlash-2 なしのほうが速い**（design: 11.0 vs 6.7 t/s）。llama.cpp と同じく、実テキストでは drafter が純減。
- prefill は深度とともに崩壊する（llsb ワークロード: 110.8 @29k → 32.9 @197k t/s）。llama.cpp layer（4 枚）の同一深度（895.7 → 570.5 t/s）と比べて **8〜14 倍遅い**。


### llama.cpp（4 枚）との比較まとめ

| 指標 | llama.cpp 4 枚 tensor（spec なし） | llama.cpp 4 枚 layer＋DFlash | llama.cpp 2 枚 tensor（spec なし） | llama.cpp 2 枚 layer（spec なし） | llama.cpp 2 枚 layer＋DFlash | Strata 2 枚＋DFlash | Strata 2 枚（spec なし） |
|------|------:|------:|------:|------:|------:|------:|------:|
| decode @実測 29〜32k（filler） | 31.7 | 66.2 | 16.9 | 14.2 | **88.7** | **6.5** | 9.6‡ |
| decode @実測 258k（filler） | 26.1 | 47.5 | 15.7 | 11.8 | 未計測 | 未計測（196,686 で 2.9） | 未計測 |
| decode @depth 0（filler） | 32.9 | 62.9 | 17.4 | 14.7 | 未計測 | 20.2※ | 11.1 |
| decode 実プロンプト | **33.2** | 8.0〜8.7 | **17.3〜17.5** | 未計測 | 未計測 | 5.1〜6.7 | 11.0 |
| prefill @実測 29〜32k（ladder） | 683.4 | 498.9 | 487.8 | 510.2 | 414.8 | 110.8 | 105.4 |
| prefill depth 0 pp8192 | 727.7 | 520.3 | 511.6 | 513.9 | 未計測 | 174.3 | — |

† Strata の filler 行は llama-split-bench と同一ワークロード（連番 filler＋継続タスク、temp 0.0、1,000 トークン生成）での再計測値。llama.cpp 2 枚 layer＋DFlash 列は `measure_ladder.py --stages 0,29184` の単点再計測（同一ワークロード・同一深度）。※ 行は初期ラダー（別 filler・短文応答タスク）の値で、ワークロードが異なるため参考値。‡ は別 filler・無ドラフトの同一深度計測（無ドラフト decode は生成内容非依存）。strata 側の実測深度（29,356 / 65,517 / 129,283 / 196,686）は連番 filler により llama.cpp のトークン化と一致することを全段で確認済み。

- **実用（実テキスト）の最高速度は llama.cpp tensor 分割（spec なし）の 33 t/s 一択**。DFlash-2 は両エンジンとも実テキストで純減だった。
- 合成テキスト（反復 filler）に限れば llama.cpp layer + DFlash の 47〜88.7 t/s が最高だが、実ワークロードでは再現しない。
- **同一ワークロード・同一深度・同一 2 枚でも llama.cpp が圧勝**: decode（DFlash あり）は strata 6.5 t/s に対し llama.cpp layer+DFlash 88.7 t/s（**13.6 倍**）、prefill は 110.8 対 414.8〜510.2 t/s（**3.7〜4.6 倍**）。llama.cpp 側の drafter はこの filler で採択率 0.987 を出すが strata 側は 0.15 前後で、drafter 実装の差がそのまま速度差になっている。
- Strata は GPU 2 枚縛り + Turing で最適化カーネルが効かず、prefill / decode とも llama.cpp を下回った。32k での prefill は llama.cpp 4 枚の 1/8 以下。

### llama.cpp 2 枚構成の詳細（spec なし、GPU 0/1）

![2 枚構成の結果](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-2gpu-262k/split-bench-ja.png)

| depth | layer prefill | layer decode | tensor prefill | tensor decode |
|--------|--------------|--------------|----------------|---------------|
| 29,184 | 510.2 | 14.17 | 487.8 | 16.86 |
| 64,867 | 467.4 | 13.84 | 427.8 | 16.97 |
| 128,715 | 401.7 | 13.14 | 357.8 | 16.52 |
| 196,380 | 330.7 | 12.34 | 292.0 | 16.11 |
| 257,591 | 278.7 | 11.83 | 247.0 | 15.66 |

- 2 枚 tensor の decode は 4 枚 tensor（26〜33 t/s）のちょうど半分（重み読みが 2 枚に集中するため帯域比どおり）。
- **layer 分割は「2 枚のほうが 4 枚より速い」**（depth 0 で 14.7 vs 10.5 t/s、258k で 11.8 vs 8.1 t/s）。layer 分割の decode は各カードの担当層を直列に読むため GPU 数を増やしても 1 トークンあたりの総読みバイトは変わらず、GPU 境界あたりの伝送・同期オーバーヘッド（4 枚で 3 境界、2 枚で 1 境界）が差として出る。VRAM が足りるなら layer 分割を 4 枚に増やす意味はほぼない、が本モデルでも再確認された。
- 実プロンプト（tensor 参照）: design 17.50 / review 17.38 / qa 17.34 t/s で、合成 filler（15.7〜17.0 t/s）と同等。補正係数 1.002。

### 1M コンテキストの可否（llama.cpp、tensor 分割）

`-c 1048576` でのロードに成功。hybrid SWA のおかげで KV は小さく、4 枚で 8.1〜8.7 GiB / 枚に収まった:

| 項目 | 値 |
|------|------|
| サーバ起動 | `n_slots = 4, n_ctx_slot = 1048576, kv_unified = true` で起動 OK |
| VRAM 使用量 | 8,151 / 8,719 / 8,151 / 8,719 MiB（ctx 1M ロード直後） |
| 動作確認 | 新規プロンプト 41,114 トークンを一括投入 → prefill 655.9 t/s、17×23=391 を正答して停止（decode 27.6 t/s @41k） |

単一シーケンスで 1M まで伸ばしても、global 13 層の KV が f16 で約 13.7 GiB（4 枚で +3.4 GiB / 枚）しか増えないため、VRAM 的には余裕がある。実 fill は時間の都合で未実施（258k までの ladder で動作は確認済み）。

### 所感

- **Muse Glimmer 1.5 30B は T4 4 枚で快適に動く**。INT4-Q4_K（14.61 GiB）+ f16 KV で 262k ctx 時に各カード 6.4〜6.8 GiB に収まり、decode は depth にほぼ依存せず 26〜33 t/s（tensor 分割）。256k 超でも decode がほぼ落ちないのは SWA 構成の恩恵で、1M コンテキストも VRAM 的に問題なく載る。
- **DFlash-2 drafter は現時点では「合成ベンチマーク向け」**。反復 filler では採択率 0.96〜0.99 で劇的に速くなるが、実テキストでは両エンジンとも採択率 6〜14% に崩落し、drafter 分のオーバーヘッドで decode が 2〜3 倍遅くなる。llama.cpp では temperature 0 / chat template あり / feature 供給経路変更のいずれでも改善せず、**draft 窓のチューニング（n-max 2〜15、p-min 0.3）でも spec なしを 1 度も上回らなかった**。Strata（drafter と一体化して開発されたエンジン）でも採択率 7〜12% だったことから、**INT4 drafter 自体の実テキスト適合度が低い可能性が高い**。BF16 drafter の GGUF 化や実装側の修正を待つしかない。
- **layer / tensor の傾向は dense モデルの通例どおり**: decode は tensor が 3.1〜3.2 倍速く、prefill は layer が速い。ただし **layer 分割は GPU を増やすと逆に遅くなる**（2 枚 14.7 t/s vs 4 枚 10.5 t/s @depth 0）。layer 分割 decode の総読みバイトは GPU 数で不変で、境界あたりの伝送・同期オーバーヘッド（4 枚で 3 境界）が効く。4 枚以上で layer 分割する意味は VRAM 拡張以外にない、が dense モデルでも再確認された。
- **Strata の strata-glimmer は T4 では本品ではない**。GPU 2 枚までの制限に加え、prefill が深度とともに 110.8 → 32.9 t/s に崩壊する（`--no-tc16` / `--fast-exp2` / `--host-selector 0` / `--prefill-chunk` のいずれでも回復せず）。同一ワークロード・同一実測深度の llama.cpp 2 枚とは decode 6.5 対 16.9 t/s（無ドラフト）/ **88.7 t/s（llama.cpp layer+DFlash、13.6 倍差）**、prefill 3.7〜4.6 倍差。llama.cpp 側の drafter は反復 filler で採択率 0.987 に対し strata 側は 0.15 前後で、**DFlash-2 drafter の実装品質が速度差の主因**に見える。GSQ-RCO の軽量量子（IQ2_XS 10.23 GiB など）を使えば decode はもう少し伸びる可能性があるが、prefill の崩壊は解消しないと見る。
- llama.cpp の DFlash + tensor 分割のクラッシュ（#28777）は 2026-09 から open の既知問題。修正されれば tensor 分割 + DFlash も試せるが、実テキスト採択率の問題が解決しない限り利益は出ない。

## 添付

- [spec なし run の run-info.json](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-262k/run-info.json) と [図（日本語）](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-262k/split-bench-ja.png) ・ [図（英語）](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-262k/split-bench-en.png)
- [spec なし run の結果（layer / tensor / pp0 / 実プロンプト）](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-262k/results-layer.json)（`results-tensor.json`・`results-*-pp0.json`・`results-real.json` 同梱）
- [DFlash-2 run の run-info.json](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-dflash-layer-262k/run-info.json) と [図（日本語）](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-dflash-layer-262k/split-bench-ja.png) ・ [図（英語）](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-dflash-layer-262k/split-bench-en.png)
- [DFlash-2 run の結果（layer / pp0 / 実プロンプト）](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-dflash-layer-262k/results-layer.json)（`results-layer-pp0.json`・`results-real.json` 同梱）
- サーバ起動引数: [spec なし layer](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-262k/argv-layer.txt) / [spec なし tensor](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-262k/argv-tensor.txt) / [DFlash-2 layer](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-dflash-layer-262k/argv-layer.txt)
- [2 枚構成 run（spec なし layer/tensor）の run-info.json](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-2gpu-262k/run-info.json) と [図（日本語）](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-2gpu-262k/split-bench-ja.png) ・ [図（英語）](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-2gpu-262k/split-bench-en.png) ・ [結果](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-2gpu-262k/results-layer.json)（`results-tensor.json`・`results-*-pp0.json`・`results-real.json`・`argv-*.txt` 同梱）
- [2 枚 layer＋DFlash の単点再計測（depth 29,216・llama-split-bench ワークロード）の結果](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/muse-nospec-2gpu-262k/results-2gpu-dflash-32k.json)
- Strata（strata-glimmer）: [llama-split-bench 同一ワークロードでの深度ラダー結果（DFlash あり・実測 29,356〜196,686）](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/strata-glimmer/results-strata-llsb-ladder.json)、[その計測スクリプト](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/strata-glimmer/strata_llsb_ladder.py) ・ [実プロンプト結果（DFlash あり）](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/strata-glimmer/results-strata-real.json) ・ [DFlash なしの比較計測](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/strata-glimmer/results-strata-nodraft.json) ・ [チューニングプローブ（--no-tc16 / --fast-exp2）の結果](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/strata-glimmer/results-strata-probe.json) ・ [run config](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/strata-glimmer/run-config-muse.json) ・ [初期ラダーの計測スクリプト](attachment/2026-12-23_010811_comparing_dflash2_and_strata_glimmer_of_muse_glimmer_1_5_30b_on_4x_tesla_t4/strata-glimmer/muse_ladder.py)
- 1M プローブの測定値は「1M コンテキストの可否」の表に転記（生ログはサイトビルドの添付形式制限により添付せず）

