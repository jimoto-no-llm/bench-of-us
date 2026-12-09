# GTX 1650 4GB + 24GB RAM で RustingStrata 改造版により Qwen4-35B-A3B（IQ3_XXS）を実生成 30+ tok/s で回す

- **作成者**: motchii709
- **作成日**: 2026-12-09

## 概要

NVIDIA GeForce GTX 1650（VRAM 4 GiB・Turing `sm_75`）+ 24 GiB DDR4-2133 RAM の省電力デスクトップ PC（Windows 11 ネイティブ）上で、[RustingStrata 改造フォーク](https://github.com/motchii709/RustingStrata) を用いて **Qwen4-35B-A3B（GSQ-RCO IQ3_XXS・GGUF 計 25.19 GiB）** を動作させ、`bench`（`pp256/tg128`）および日本語＋Rust コード実生成の速度・メモリ消費量を計測した。

結果は `bench` で最大 **44.4 tok/s**（無劣化 **29.7 tok/s**）、日本語＋コードの実生成で **31.4〜33.7 tok/s**（`--tail-skip 2` + `suffix,ngram-mod` 投機デコード）に到達した。`--pin` なしの通常運用時、プロセス物理 RAM（Peak Working Set）は **3.26 GiB**（Private Bytes **2.87 GiB**）、GPU VRAM 増分は **約 2.5 GiB**（ピーク温度 **56°C**）に収まった。

## ハードウェア

| 項目 | 内容 |
|------|------|
| コンピュータ / マザーボード | MSI A520M-A PRO (MS-7C96) |
| GPU | NVIDIA GeForce GTX 1650 × 1（VRAM 4 GiB GDDR6、Turing `sm_75`） |
| GPU 接続 | PCIe 3.0 x16 |
| CPU | AMD Ryzen 5 5500（6 コア / 12 スレッド） |
| メモリ | 24 GiB DDR4-2133（8 GiB + 16 GiB、実効 2133 MT/s） |

## ソフトウェア環境

| 項目 | 内容 |
|------|------|
| OS | Windows 11 Pro（Build 26300、ネイティブ実行・WSL 不使用） |
| GPU ドライバ | NVIDIA 616.92 |
| 推論エンジン | [motchii709/RustingStrata](https://github.com/motchii709/RustingStrata)（commit `b578528`、ベース: `RustingStudio/RustingStrata` `2df232d`、CUDA `sm_75` ネイティブビルド） |

## ベンチマーク

### 条件

| 項目 | 内容 |
|------|------|
| ツール | RustingStrata 内蔵の `bench`（`--pp 256 --tg 128 --reps 1`）および `generate`（日本語＋Rust コード生成プロンプト、`-n 128` / `-n 384`）。`llama-split-bench` は `llama-server` 専用のため非適用 |
| モデル | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`（2 分割 GGUF・計 25.19 GiB = アクティブ重み 14.34 GiB + 遅延 PLE 10.99 GiB、40 層 = 30 DeltaNet + 10 QSA Attn、256 エキスパート top-8、MTP 1 層） |
| 共通オプション | `--gpu --kv turbo2 --cache-ram 0 --ctx 4096 --threads 5` |
| KV キャッシュ | `turbo2`（ctx 4096 で 11 MB） |
| 投機的デコード | MTP（`--mtp 0/1`）および n-gram 投機（`--spec-type suffix,ngram-mod --spec-draft-n-max 8/16`） |

### 結果

#### 1. 内蔵 `bench`（`--pp 256 --tg 128 --reps 1`）

| 条件 | prefill (tok/s) | decode (tok/s) | 備考 |
|------|------:|------:|------|
| ベースライン（`--mtp 0 --chunk 2048 --vram-margin 512`） | 16.0 | 20.0 | expert slots 251 MB、VRAM hit 24.7% |
| MTP 1（`--mtp 1 --chunk 512 --vram-margin 384`） | 22.4 | 21.4 | MTP 採用 76.8%、hit 42.5% |
| MTP 1 + n-gram 8（無劣化、`--chunk 256 --vram-margin 320`） | 71.0 | 25.0 | hit 47.5% |
| MTP 1 + n-gram 16（無劣化、`--chunk 256 --vram-margin 320`） | 72.1 | 29.7 | hit 48.5%、worker busy 19.69 ms/tok |
| MTP 1 + `--tail-skip 5`（`--chunk 256 --vram-margin 320`） | 76.4 | 34.0 | MTP 採用 72.2%、worker busy 9.26 ms/tok |
| MTP 1 + n-gram 16 + `--tail-skip 4`（`--chunk 256 --vram-margin 320`） | — | **44.4** | hit 49.2%、worker busy 7.76 ms/tok |

#### 2. 日本語＋Rust コード実生成（`generate`）

プロンプト: 「Rustでメモリ安全なシングルトンパターンを実装する簡潔な方法と注意点を日本語とコード例で教えてください。」

| 条件 | 生成長 | decode (tok/s) | 備考 |
|------|------:|------:|------|
| 無劣化（`--mtp 1` + n-gram 16、`--chunk 256 --tail-skip 0`） | 128 tok | 11.92 | hit 36.5%、worker busy 66.87 ms/tok |
| 品質重視（`--mtp 1` + n-gram 16、`--chunk 256 --tail-skip 4`） | 128 tok | 26.21 | hit 40.7%、正常な日本語＋Rust 出力 |
| バランス（`--mtp 1` + n-gram 16、`--chunk 256 --tail-skip 5`） | 128 tok | 26.89 | hit 35.4%、正常な日本語＋Rust 出力 |
| 最速実用（`--mtp 0` + n-gram 16、`--chunk 128 --tail-skip 2`、空き VRAM 3.1 GiB 時） | 128 tok | **33.66** | ngram 採用 66.7%、hit 19.4%、正常出力 |
| 最速実用・通常運用（同上、`--pin` なし、デスクトップ VRAM 1.1 GiB 使用時） | 384 tok | **31.42** | Peak WS 3.26 GiB、GPU ピーク 3,570 MiB |
| 参考（`--tail-skip 1`） | 128 tok | 33.91 | 反復ループに崩壊するため実用不可 |

#### 3. 運用時のメモリ・VRAM 消費量（384 tok 実生成時）

| 項目 | `--pin` なし（推奨） | `--pin` + `STRATA_NO_TRIM_WS=1` |
|------|------|------|
| decode 速度 | **31.42 tok/s** | 20.71 tok/s |
| プロセス Private Bytes（OS Commit 増分） | **2.87 GiB**（+2.89 GiB） | 2.78 GiB（+2.98 GiB） |
| プロセス物理 RAM（Peak Working Set） | **3.26 GiB** | 5.95 GiB |
| システム空き RAM 減少量 | **-3.20 GiB** | -6.03 GiB |
| GPU VRAM 増分 / 全体ピーク（残り空き） | **+2,485 MiB** / 3,570 MiB（空き 366 MiB） | +2,348 MiB / 3,506 MiB（空き 430 MiB） |
| GPU ピーク温度 | **56°C** | 54°C |

### 所感

- **4 GiB VRAM でも 35B MoE が実生成 30 tok/s 超え**: DeltaNet 中心のアーキテクチャと `turbo2` KV（ctx 4096 で 11 MB）のおかげで 4 GiB VRAM に共有層・状態が収まり、CPU エキスパート計算＋`--tail-skip 2`＋`suffix,ngram-mod` 投機デコードの組み合わせで実生成 31〜34 tok/s まで伸ばせた。
- **ボトルネックは VRAM 空き容量と DDR4-2133 帯域**: 共有層・状態・scratch で約 3,000 MB を使うため、VRAM に常駐できるエキスパートは全 10,240 個中 0.3〜2%（30〜251 MB）に留まる。1 トークンあたり 360.9 MB のエキスパート計算の大半が CPU 側（DDR4-2133）へ流れるため、`--tail-skip` で下位エキスパートを間引く効果が非常に大きい（ただし `tail-skip 1` は品質崩壊）。
- **スレッド数とピン留めの罠**: 6 コア / 12 スレッドの Ryzen 5 5500 では `--threads 5` が最適で、`--threads 6 --fast-cpu` は OS / GPU 連携スレッドと競合して 12.60 tok/s まで落ちた。また Windows 環境では `--pin` なし（Working Set トリミング有効）の方が物理 RAM 消費が約半分（3.26 GiB）で済み、384 tok 生成でも高速だった。
