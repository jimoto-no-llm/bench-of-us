# Tesla V100-SXM2-16GB 1〜6 枚で Mistral 5（NemoChonk-Nano-95B）の構成別スケールを比較

- **作成者**: wjsghk7664
- **作成日**: 2026-12-25

## 概要

EPYC 7452 × 2（RAM 1 TiB）と Tesla V100-SXM2-16GB × 6（PCIe Gen3 x8 接続 2 枚＋NVLink 2.0 フルメッシュ 4 枚）の単一サーバー上で、自作の Volta（`sm_70`）向け推論エンジン [VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) `v0.4.5` を用い、`Mistral 5 (NemoChonk-Nano-95B-A7B-Preview)` の `VTQ-4.2bpw`（48.17 GB）と `VTQ-5.1bpw`（59.84 GB）を 1 / 2 / 4 / 5 / 6 枚構成で計測した。全 GPU 定格 TDP 300 W・定格クロック（HBM2 877.5 MHz / SM ≤ 1,530 MHz）での実測値である。

1〜2 枚では CPU（60 スレッド AVX2+FMA）＋GPU ハイブリッドオフロード（S3）で 95B MoE を RAW 61〜106 tok/s・ロスレス MTP 最大 163.9 tok/s で実行でき、4 枚 NVLink で 100% VRAM 常駐（4K prefill 5,069.0 tok/s・ロスレス MTP 最大 264.0 tok/s）へ移行する。さらに 4 枚 NVLink に PCIe 接続の 1〜2 枚を足す 5〜6 枚混在構成では、Mixer/Dense 層を NVLink 4 枚内に留めつつ PCIe GPU をルーティング済み MoE 補助計算専用（非対称 `TP4-NVLink + EP-Aux`）とすることで、単純な 6 枚均等 `TP-EP-6` 比で 4K prefill を 1.97 倍（2,646.4 → 5,200.1 tok/s）に引き上げつつ 5.1bpw 全量常駐と NVLink GPU あたり +2.34 GB の KV 余白確保を両立できた。

※ 本レポートは `llama.cpp` / `llama-split-bench` ではなく、独自量子化（`VTQ 1.0`）および内蔵ベンチマーク（`vx bench` / `vx-prefill`）による計測結果であるため、`llama-split-bench` 計測値とはそのまま横並び比較できない点に注意されたい。

## ハードウェア

| 項目 | 内容 |
|------|------|
| コンピュータ / マザーボード | ASUS RS720A-E9-RS12V2 / ASUSTeK KNPP-D32-R Series |
| GPU | Tesla V100-SXM2-16GB × 6（VRAM 16 GB / 枚） |
| GPU 接続 | GPU 0, 1: PCIe Gen3 x8 / GPU 2〜5: PCIe Gen3 x16・NVLink 2.0 フルメッシュ（`NV2`）、全 GPU 定格 300 W・HBM2 877.5 MHz・SM ≤ 1,530 MHz（ECC DBE = 0） |
| CPU | AMD EPYC 7452（32C/64T）× 2（計 64C/128T） |
| メモリ | 1.0 TiB（DDR4 ECC、16ch） |

## ソフトウェア環境

| 項目 | 内容 |
|------|------|
| OS | Ubuntu 24.04.5 LTS / Linux 6.8.0-147-generic |
| GPU ドライバ | NVIDIA 580.178.04 |
| エンジン | [VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) `v0.4.5`（C++20 / CUDA `sm_70`、ネイティブ `VTQ 1.0`） |

## ベンチマーク

### 条件

| 項目 | 内容 |
|------|------|
| ツール | VoltaXceed 内蔵 `vx-prefill`（Pure Prefill）・`vx bench`（Decode、自作計測） |
| モデル | Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`) [`VX-NemoChonk-Nano-95B-VTQ-4.2bpw`](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw)（48.17 GB） / [`VX-NemoChonk-Nano-95B-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-5.1bpw)（59.84 GB）＋付属 `mistral5_mtp` サイドカー（depth=3） |
| 測定構成 | `1× PCIe`（4.2bpw S3）/ `2× Pure PCIe [0,1]`（4.2bpw S3）/ `4× NVLink [2,3,4,5]`（4.2bpw 全 VRAM）/ `5× Hybrid [0,2,3,4,5]`（5.1bpw `EP-Aux 4+1`）/ `6× Hybrid [0,1,2,3,4,5]`（5.1bpw・4.2bpw `EP-Aux 4+2`） |
| Prefill 条件 | `vx-prefill prefill --max-context 33792 --reps 4`（`--chunk 4096` on 1×/2×、`--chunk 2048` on 4×/5×/6×）、内部ウォームアップ＋初回計測（#0）を除いた #1〜#3 の Best-of-3、4K / 16K / 32K（Tekken v15 トークン列） |
| Decode 条件 | `vx bench --slots 1 --ctx 4096 --each-item --n 1 --reps 4 --max-tokens 256 --no-reuse`（ウォームアップ除外 Best-of-3）、プロンプトは `sparkDash` EN 3 領域（`structured_c1` / `code_c1` / `prose_c1`） |
| 投機的デコード | RAW（`--draft 0`）、100% 厳密ロスレス MTP（`d=3`, `--no-relax`, `T=0.0` および `T=0.7` `top_k=40, top_p=0.95`）、既定 Relaxed MTP（`d=3`, `T=0.0`, `--relax 0.30 --relax-prose 0.10`、非ロスレス）を分けて記載 |
| 整合性検証 | `vx gpu-kcheck --mode exact` / `--mode reproducible`（`bit_diffs = 0`, `kl = 0.0`）、`vx-prefill --decode-check 8`（全構成 `0` failures・次トークン完全一致） |

### 結果

#### 1. Pure Prefill（`vx-prefill`、tok/s、TTFT 分離）

| depth | prefill 1x PCIe (4.2bpw) | prefill 2x PCIe (4.2bpw) | prefill 4x NVLink (4.2bpw) | prefill 5x Hybrid (5.1bpw) | prefill 6x Hybrid (5.1bpw) | prefill 6x Hybrid (4.2bpw) |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 1639.4 | 2181.7 | 5069.0 | 5031.1 | 5200.1 | 5242.3 |
| 16384 | 1542.2 | 1969.3 | 4695.6 | 4679.3 | 4794.9 | 4827.3 |
| 32768 | 1449.9 | 1847.2 | 4412.1 | 4464.4 | 4567.1 | 4602.9 |

参考: 6× V100（5.1bpw）で非対称補助を無効化した従来の均等 `TP-EP-6`（`VX_M5_EP_AUX=0`）では 4K prefill が 2,646.4 tok/s となり、`EP-Aux 4+2` により 1.97 倍（+96.5%）となった。

#### 2. Decode（`vx bench`、`sparkDash` EN 3 領域、ctx 4096 / 256 tok、カッコ内は 1 ラウンド平均受容トークン数 `E[τ]`）

| 構成（量子化・常駐） | RAW `T=0.0`（Struct / Code / Prose） | ロスレス MTP `T=0.0`（Struct / Code / Prose） | ロスレス MTP `T=0.7`（Struct / Code / Prose） | Relaxed MTP `T=0.0`（Struct / Code / Prose） |
|---|---:|---:|---:|---:|
| 1× PCIe（4.2bpw・VRAM 21–23%＋CPU S3） | 74.81 / 63.31 / 61.04 | 101.85 (2.91) / 78.15 (2.84) / 54.78 (2.01) | 98.12 (3.31) / 66.77 (2.82) / 48.75 (2.12) | 117.27 (3.53) / 90.29 (3.36) / 70.06 (2.67) |
| 2× Pure PCIe [0,1]（4.2bpw・VRAM 52–56%＋CPU S3） | 105.93 / 94.92 / 90.69 | 163.86 (2.97) / 144.57 (3.08) / 94.40 (2.05) | 134.64 (3.11) / 119.96 (2.84) / 89.75 (2.10) | 162.51 (3.27) / 155.65 (3.36) / 125.43 (2.75) |
| 4× NVLink [2,3,4,5]（4.2bpw・100% VRAM） | 156.67 / 156.16 / 156.67 | 257.00 (2.94) / 263.95 (3.01) / 171.55 (1.98) | 215.67 (2.98) / 215.31 (2.69) / 155.21 (2.11) | 305.79 (3.49) / 278.74 (3.36) / 231.99 (2.70) |
| 5× Hybrid [0,2,3,4,5]（5.1bpw・`EP-Aux 4+1`） | 152.99 / 152.46 / 152.97 | 260.94 (2.98) / 256.39 (2.99) / 174.02 (2.08) | 223.02 (3.01) / 211.83 (2.64) / 154.76 (2.14) | 312.96 (3.66) / 282.91 (3.40) / 242.09 (2.79) |
| 6× Hybrid [0,1,2,3,4,5]（5.1bpw・`EP-Aux 4+2`） | 144.36 / 143.61 / 144.24 | 267.79 (3.04) / 247.55 (2.92) / 174.33 (2.04) | 216.04 (3.02) / 188.34 (2.49) / 152.19 (2.09) | 302.80 (3.64) / 281.01 (3.40) / 230.51 (2.80) |
| 6× Hybrid [0,1,2,3,4,5]（4.2bpw・`EP-Aux 4+2`） | 未計測 | 251.00 (2.89) / 259.96 (2.99) / 173.94 (1.98) | 未計測 | 301.44 (3.48) / 278.97 (3.36) / 234.69 (2.72) |

### 再現コマンド例（4× V100 NVLink 4.2bpw）

```bash
./build-volta/vx gpu-kcheck /path/to/VX-NemoChonk-Nano-95B-VTQ-4.2bpw-00001-of-00003.gguf --stages 2,3,4,5 --mode exact

./build-volta/vx bench /path/to/VX-NemoChonk-Nano-95B-VTQ-4.2bpw-00001-of-00003.gguf \
  --stages 2,3,4,5 --slots 1 --ctx 4096 --each-item --no-relax --no-reuse --n 1 --reps 4 --max-tokens 256 --temperature 0.0 \
  --set benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json

for p in p4k.tok p16k.tok p32k.tok; do
  ./build-volta/vx-prefill prefill /path/to/VX-NemoChonk-Nano-95B-VTQ-4.2bpw-00001-of-00003.gguf \
    --stages 2,3,4,5 --prompts "$p" --max-context 33792 --chunk 2048 --reps 4 --decode-check 8
done
```

### 所感

- **NVLink＋PCIe 混在環境での非対称配置の効き**: V100-SXM2 の 4 枚 NVLink に PCIe Gen3 x8 の 1〜2 枚を単純に混ぜて均等 `TP-EP` すると、全層の AllReduce が PCIe 帯域に引きずられて prefill が半減近くまで落ちる。Mixer/Dense を NVLink 4 枚内に閉じて PCIe 側を補助エキスパート専用に分離したところ、5.1bpw の全量 VRAM 常駐と NVLink GPU あたり +2.34 GB の KV 余白（80 vs 100 エキスパート）を確保しつつ、4× 4.2bpw を上回る 4K〜32K prefill を維持できた。
- **1〜2 枚オフロード時の MTP の向き不向き**: 1× V100 オフロード構成では、受容率が伸びる Struct/Code はロスレス MTP で 74.8 → 101.9 tok/s・63.3 → 78.2 tok/s と伸びる一方、散文（Prose）のように `E[τ] ≈ 2.0` 付近まで下がる入力では複数トークン同時検証で呼ばれるエキスパート数が増えて RAM 側転送が膨らみ、RAW（61.0 tok/s）よりわずかに遅くなる（54.8 tok/s）現象が確認できた。
- **今後の確認点**: 本計測は 4K コンテキストでの decode と 4K〜32K の pure prefill に留めている。長コンテキスト（64K〜256K）での深度別 decode 低下カーブや、標準 `llama.cpp`（`llama-split-bench`）との同一マシン比較は今後別レポートとして追記予定。
