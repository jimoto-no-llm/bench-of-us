# Tesla T4 4 枚で Qwen4-35B-A3B の split-mode・MTP・engram 配置を比較

- **作成者**: MG8853
- **作成日**: 2026-12-04

## 概要

Qwen4-35B-A3B（メイン ~35B / active ~3.8B の MoE、Per-Layer N-gram Embedding（engram）~20.5B を含む総 ~56B、MTP head 内蔵、1M コンテキスト）を Tesla T4 × 4（15 GB / 枚）で計測した。モデルは Unsloth Dynamic v3.1 の **UD-Q4_K_XL**（本体 24.7 GB + engram 11.5 GB = 36.2 GB、MTP head は本体 GGUF に内蔵）。llama-split-bench で 262k コンテキストまで layer / tensor 分割・MTP あり / なし・engram（`per_layer_token_embd`）GPU 載せ / CPU 載せを比較した。vLLM・SGLang・TokenSpeed は T4 では動作せず、Strata は **PR #7774（Qwen4-35B-A3B の q4_lite 対応、未マージ）を取り込んだ改造版**で動作させた（下記「推論エンジン試行」「Strata（改造版）での計測」）。decode は 32k では llama.cpp の tensor 分割 + MTP が **65.4 t/s** で最速。改造版 Strata は MTP sidecar 付きで、実トークン深度を揃えた再計測において実測 259,601 で **44.9 t/s**（llama.cpp 同深度 37.1 を +21% 上回る）ただし 32k〜196k では llama.cpp が先行し、decode での優位は深い深度に限定的（200 トークン生成で採択率の揺れが大きい）。prefill は改造版 Strata が **1,900〜2,315 t/s** で、同一実トークン深度の llama.cpp に対し layer 比 **1.7〜6.9 倍**（深度とともに拡大）。llama.cpp の MTP は decode を layer で最大 3.2 倍 / tensor で最大 2.0 倍加速する一方 prefill を 1.2〜1.4 倍遅くするが、Strata では prefill へのペナルティはほぼない。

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
| Strata 0.2.25（Terminal を正式インストーラで導入） | **カタログ版は不可。PR #7774（saatvik-viniak）「[Engine] qwen4exp: Qwen4-35B-A3B (q4_lite) support」を取り込んだ改造版で動作**（詳細は下の「Strata（改造版）での計測」節）。T4（Turing sm_75）は ready-made engine で対応、改造版エンジンを `STRATA_GEOMETRY=q4_lite` でソースビルドした。ただし Terminal のカタログ照合（`not a model size Strata knows`）は残るため、serve を `python -m serve.server --engine strata --config <手書き run config>` で直接起動した |

llama.cpp 以外のエンジンは Qwen4 の day-0 対応謳い文句に対し、stable / main にはまだ Qwen4 実装が届いておらず、T4（sm75）で載る量子化フォーマットも存在しない。現状、Qwen4-35B-A3B をローカル T4 で動かす現実解は llama.cpp 一択。

### Strata（改造版）での計測

Terminal のカタログ照合は通らないため、**PR #7774 の改造コードを直接使う**構成にした。手順:

1. **PR #7774 を取り込んだエンジンをビルド**（T4 = sm_75、`q4_lite` ジオメトリを明示）:

```sh
cd ~/Strata   # git fetch origin pull/7774/head:pr-7774 && git checkout pr-7774（ac85058）
cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
      -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=75 -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j 30
```

2. **trunk view への変換**（llama.cpp の融合テンソル `attn_qkv_gate` / `ssm_beta_alpha` / `hc_*_down_inject` をエンジンレイアウトに byte-exact に分割し、`block_count` 41 → 40 trunk + MTP ブロック分離）:

```sh
python3 terminal/tools/qwen4_split_gguf.py \
    --gguf ~/models/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --out  ~/models/qwen4/qwen4-35b-a3b-trunk40.gguf
# → 1021 tensors, trunk 40 (+1 MTP left out), 320 splits、24.1 GB
```

3. **pack と expert profile**:

```sh
python3 terminal/tools/iq_pack.py --gguf ~/models/qwen4/qwen4-35b-a3b-trunk40.gguf \
    --out ~/models/qwen4/pack-trunk40 --compat-bf16
# index.txt 901 tensors（252 served natively, arena 0.75 GiB）、dense.bin、tokenizer/
python3 terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256
# 10240 ranked pairs
```

4. **run config を手書きし、serve/server.py を直接起動**（Terminal の `--model-path` はカタログ照合で弾くため）:

```json
{ "model_name": "qwen4-35b-a3b-ud-q4_k_xl-strata", "arch": "qwen4exp",
  "exe": "~/Strata/build-q4lite/strata",
  "args": ["--serve", "--pack", "…/pack-trunk40",
           "--native", "…/qwen4-35b-a3b-trunk40.gguf",
           "--native-dense-gguf", "…/qwen4-35b-a3b-trunk40.gguf",
           "--ple-gguf", "…/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
           "--expert-profile", "…/terminal/data/expert-profile.bin",
           "--expert-cache", "auto", "--prefill", "4096", "--spec", "2",
           "--max-context", "262144", "--kv", "int8", "--vram-reserve-mib", "512",
           "--gpu", "0,1,2,3"],
  "gpu": [0,1,2,3],
  "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "STRATA_NO_ARENA_THP": "1", "STRATA_BF16_TC": "1"},
  "tokenizer": "…/pack-trunk40/tokenizer", "drafting": "off",
  "sampling": {"temperature": 0.7, "top_p": 0.9} }
```

```sh
python -m serve.server --engine strata --config qwen4-strata.json --port 8080
# → ready: http://127.0.0.1:8080/v1 （OpenAI / Anthropic、context 262144 tokens）
#   layer split across GPUs [0, 1, 2, 3] (auto)、cards 7.9 / 8.4 / 8.7 / 9.6 GiB 使用
```

条件: llama.cpp 計測と同一の unsloth UD-Q4_K_XL ファイル（trunk view 化）。測定は `/v1/chat/completions` のエンジン自身の `timings`（`prompt_per_second` = prefill、`predicted_per_second` = decode）、filler 読み + 生成 200 トークン（短文は 1〜200）、`--kv int8`。drafting は 2 段階で計測: ①なし（`--spec 2` の suffix/lookup drafting、draft 3〜9 トークン中 0〜3 採択）②**公式 MTP sidecar を `tools/mtp_qwen4_rt.py` で変換した drafter runtime**（`dense.bin` 1.15 GB + `experts.bin` 0.86 GB）を `--mtp mtp/rt --spec 4 --spec-min-p 0.5` で接続（draft 4〜6 トークン中 2〜3 採択、~50%）。

**深度の勘定に関する注意**: strata エンジンが報告する `prompt_n` は、反復 filler を重複排除した内部カウントで、llama.cpp のトークン化と一致しない。同一 filler テキストの文字数/トークン数は strata で約 6.06、llama.cpp で約 4.29（llama.cpp 実測: 137,718 文字 → 32,093 トークン）。短いプロンプト（〜500 トークン）では両者一致するため、反復ブロックの 2 個目以降がエンジン内部でキャッシュされている。このため strata 側の `prompt_n` を llama.cpp 側の深度と直接比較することはできず、llama.cpp との比較は次の「実トークン深度を揃えた再計測」で行う（追試 2026-12-23: llama.cpp 側の実測深度に対応する文字数を投入し、MTP sidecar 付きで 258k まで再計測。生成 200 トークン）。

| depth（実測 prompt_n） | prefill t/s | decode t/s（drafting なし） |
|--------|------|------|
| 349 | 301.6 | 51.8 |
| 1,250 | 801.0 | 54.3 |
| 4,910 | 975.1 | 39.1 |
| 19,007 | 2,081.9 | 38.1 |
| 37,997 | 2,076.5 | 38.0 |
| 75,978 | 2,452.1 | 37.6 |
| 116,328 | 2,413.0 | 35.8 |
| 153,138 | 2,133.3 | 33.5 |

### MTP sidecar 接続の結果（decode t/s）

| depth（実測 prompt_n） | drafting なし | MTP sidecar（`--spec 4`） | 差 |
|--------|------:|------:|------:|
| 347 | 52.4 | 52.9 | +1% |
| 19,007 | 38.1 | 40.1 | +5% |
| 37,997 | 38.0 | 39.9 | +5% |
| 75,978 | 37.6 | 38.9 | +3% |
| 116,328 | 35.8 | 38.4 | +7% |
| 153,138 | 33.5 | 38.1 | +14% |

MTP 接続でも prefill へのペナルティはほぼない（報告 19,007: 2,081.9 → 2,042.9、報告 153,138: 2,133.3 → 2,099.0。llama.cpp では MTP 有効化で prefill が 1.2〜1.4 倍遅くなるのと対照的）。深度が深いほど MTP の利益が大きい（strata 報告値の最深点で +14%）。

llama.cpp 計測との比較（**実トークン深度を揃えた再計測**。strata は llama.cpp 側の実測深度に対応する文字数を投入し MTP sidecar 付きで再計測した。llama.cpp は 1,000 トークン生成の定常 decode、strata は 200 トークン生成で、strata 側の draft 採択率の揺れが decode に直接出る点に注意）:

| 実トークン深度（両エンジン共通） | strata 報告 prompt_n | strata prefill | llama.cpp layer prefill | 倍率（layer 比） | strata decode（MTP sidecar） | llama.cpp tensor decode（MTP あり） | draft 採択率 |
|--------|------:|------:|------:|------:|------:|------:|------:|
| 32,093 | 22,842 | 1,900.2 | 1,132.7 | 1.7 倍 | 35.2 | 65.39 | 0.86 |
| 64,806 | 45,972 | 1,954.9 | 807.2 | 2.4 倍 | 51.1 | 58.67 | 0.97 |
| 128,788 | 91,212 | 2,314.7 | 557.6 | 4.2 倍 | 46.5 | 49.61 | 0.99 |
| 196,429 | 139,062 | 2,165.3 | 376.6 | 5.7 倍 | 28.5 | 42.00 | 0.44 |
| 259,601 | 183,732 | 2,017.9 | 293.2 | 6.9 倍 | 44.9 | 37.13 | 0.94 |

- **prefill は Strata が圧倒し、深度とともに差が開く**: layer 比 1.7 倍（32k）→ 6.9 倍（258k）。tensor 比（964.6 / 714.3 / 500.9 / 351.2 / 271.7）では 2.0 / 2.7 / 4.6 / 6.2 / 7.4 倍。
- **decode は深度にほぼ鈍感**（35〜51 t/s でほぼ横ばい）だが、ばらつきが大きい（200 トークン生成 × draft 採択率の揺れ。196k 点は採択率 0.44 の外れ値）。近接深度比較では 32k〜196k で llama.cpp tensor+MTP が先行し（+7〜+47%）、**実測 259,601 では strata 44.9 t/s が llama.cpp 37.1 を +21% 上回った**。ストラテジの差が効き始める交差点は 200k〜259k の間にあるが、200 トークン生成の精度では交差点の位置は確定できない。
- MTP sidecar の変換（`tools/mtp_qwen4_rt.py`、PR に付属）による decode 加速は strata 内部の同一深度比較（報告 153,138: drafting なし 33.5 → sidecar 38.1、+14%）で確認済み。採択率 ~50%（draft 4〜6 中 2〜3）。
- メモリ: expert arena 19.9 GiB を RAM（232 GiB のうち）、expert cache 9.9〜10.6 GiB を VRAM、各カード 7.9〜9.6 GiB 使用。MTP drafter は PR 記載の ~1.96 GiB 相当（dense.bin 1.15 GB + experts.bin 0.86 GB）。

### 所感

- **decode は tensor 分割 + MTP が最速**。32k で 65.4 t/s、258k でも 37.1 t/s。layer 分割は VRAM 均等割りでは decode がどうしても遅く、tensor 分割が全深度で 1.6〜1.9 倍速い（過去レポートの 27B dense / 30B-A3B MoE と同じ傾向）。
- **内蔵 MTP head は llama.cpp でそのまま使える**。`--spec-type draft-mtp --spec-draft-n-max 2` で draft acceptance は全体 0.741（4,397 / 5,934、平均 draft 長 2.67 トークン / サイクル）と高く、decode は layer で最大 3.2 倍 / tensor で最大 2.0 倍加速した。depth が深いほど加速率が上がる。
- ただし **prefill は MTP 有効化で 1.2〜1.4 倍遅くなる**（draft head がメモリ帯域と計算を消費するため）。長文一括処理など prefill 主導のワークロードでは `SPEC_ARGS` を空にして MTP を切るのが良い。
- 実プロンプト（約 100 文字の短文、depth ≈ 0）の decode は MTP あり 51.4〜57.0 t/s（採択率 0.385〜0.464 に低下）対 MTP なし 57.6〜57.8 t/s でほぼ同等。短文チャットでは MTP の利益は小さい。
- **engram は GPU 載せ一択**。layer の prefill が 1.4 倍速くなり、decode は配置差ほぼ無し。4 枚で 9.5〜10.1 GB / 枚と余裕がある。
- 従来 KV キャッシュを持つのは QSA（疎注意）層のみで、KV q8_0 のまま 258k コンテキストまで問題なく計測できた。1M コンテキスト対応モデルを 15 GB のカード 4 枚（合計 60 GB）で 258k まで伸ばせるのはこのハイブリッド構造の恩恵が大きい。
- MTP なしと MTP ありを比較した初回 run（`qwen4-35b-q4-nomtp-262k`）は `SPEC_ARGS` の環境変数上書きが効かず（`${SPEC_ARGS:-default}` は空文字列をデフォルト扱いする）、MTP ありのまま回ってしまったため、本レポートの MTP なし値は `bench.local.conf` で `SPEC_ARGS=""` を有効化した別 run（`qwen4-35b-q4-nomtp2-262k`）の値である。
- **改造版 Strata（PR #7774）は Qwen4 の新世代ハイブリッド（GDN + QSA + PLE）を T4 で動かすもう一つの現実解になった**: prefill は同一実トークン深度の llama.cpp に対し layer 比 **1.7〜6.9 倍**（深度とともに拡大、258k で 2,018 t/s）。decode は深度に鈍感で MTP sidecar 付き 35〜51 t/s（実トークン 259,601 では 44.9 t/s、llama.cpp 同深度 37.1 を +21% 上回る。ただし 200 トークン生成・採択率の揺れが大きく、196k 点は採択率 0.44 の外れ値）。32k〜196k では llama.cpp tensor+MTP が先行するため、decode での優位は深い深度に限定的。Terminal のカタログ照合を通すには feed 側の `qwen4exp_q4_lite` family 登録が必要（`strata_control/shape_engine.py` に仕組みあり）。本計測では serve を `serve/server.py` に手書き run config で直接渡して回避した。

### decode チューニングの試行（目標 100 t/s）

decode を 100 t/s に上げるため、採れるレバーをすべて試した。llama.cpp は tensor 分割 + MTP（draft n-max 2）、depth 32k で比較:

| 試行 | 構成 | depth 11 decode | depth 32k decode | 結果 |
|------|------|------:|------:|------|
| 基準 | llama.cpp tensor + MTP（draft n-max 2） | 76.27 | 65.39 | 最良 |
| draft 窓拡大 | `--spec-draft-n-max 4` | 68.5 | 50.66 | 悪化（1 ブロック MTP の自己回帰ドラフトは採択率が急落し verify 窓のコストが勝る） |
| FORCE_MMQ | `GGML_CUDA_FORCE_MMQ=ON` で再ビルド（Turing の int8 tensor core） | 75.78 | 65.32 | 変化なし（Q4_K の decode は既に MMQ 相当の経路） |
| Strata 窓拡大 | `--spec 8 --spec-min-p 0.3` | — | 37.9〜39.9 | 変化なし（draft_n はエンジン側で 4〜6 に制限される） |
| Strata 4 並列 | `parallel: 4`（batch スロット） | — | aggregate 測定不能 | スロット未稼働。per-stream が 0.5〜31 t/s で激しく不均一（リクエストの直列化） |

- llama.cpp では **65.4 t/s（32k）〜 76.3 t/s（短 depth）がこの構成の decode 上限**で、100 t/s には届かなかった。
- Strata の decode は初回ラダー内では **最大 40.1 t/s（報告深度 19,007、MTP sidecar）**。ただし実トークン深度を揃えた再計測では反復 filler への draft 採択率が高い depth 0 で 77.7 t/s・実測 64,806 で 51.1 t/s を記録しており、filler の反復性が採択率を押り上げる条件ではこれ以上に伸びる。expert cache が VRAM の半分（5,090 / 10,240 ペア）しか載らず、残りを RAM arena → PCIe 8.1 GB/s（T4 単体帯域の 1/40）で補填するのが律速。
- 1 トークンあたりの重み読み ~2.6 GB に対し、4 枚合計 1,280 GB/s から出せる理論値は ~490 t/s。実測 65〜76 t/s は効率 13〜16% で、この効率の壁を llama.cpp / Strata の現行カーネルでは突破できなかった。
- decode 上限を上げる現実的な道は帯域の広いカード: V100-PCIE 900 GB/s（PR 実績 101.7 t/s）、RTX 5090 1,792 GB/s（llama.cpp 216 t/s の外部報告）。

## 添付

- [MTP あり run の run-info.json](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/mtp-262k/run-info.json)
- [MTP あり run の結果（layer / tensor、pp0、実プロンプト）](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/mtp-262k/results-layer.json)（`results-tensor.json`・`results-*-pp0.json`・`results-real.json` 同梱）
- [MTP あり run の図（英語版）](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/mtp-262k/split-bench-en.png)
- [MTP なし run の run-info.json](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/nomtp2-262k/run-info.json) と [図](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/nomtp2-262k/split-bench-ja.png)
- [engram CPU run の結果](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/engram-cpu/results-layer.json)（図は single モード起動失敗のため未生成）
- [サーバ起動引数（MTP あり layer）](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/mtp-262k/argv-layer.txt)
- [Strata（改造版）の深度ラダー結果](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/strata-262k/results-strata-ladder.json)、[run config](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/strata-262k/run-config-qwen4-strata.json)、[計測スクリプト](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/strata-262k/strata_ladder.py)
- [Strata（改造版）の MTP sidecar 接続時の深度ラダー結果](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/strata-262k/results-strata-ladder-mtp.json)
- [Strata（改造版）の実トークン深度揃え再計測（MTP sidecar 付き・llama.cpp 実測深度 32,093〜259,601 に対応する文字数を投入）の結果](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/strata-262k/results-qwen4-strata-ladder-mtp258k.json)、[run config](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/strata-262k/run-config-qwen4-strata-mtp.json)、[計測スクリプト](attachment/2026-12-04_141939_comparing_split_modes_mtp_and_engram_placement_of_qwen4_35b_a3b_on_4x_tesla_t4/strata-262k/qwen4_ladder_mtp258k.py)