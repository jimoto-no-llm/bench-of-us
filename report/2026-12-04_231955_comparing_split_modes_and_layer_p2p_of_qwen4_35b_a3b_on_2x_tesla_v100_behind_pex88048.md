# PEX88048 配下の Tesla V100 2 枚で Qwen4-35B-A3B の split-mode と layer 分割の P2P を比較

- **作成者**: Kadumin
- **作成日**: 2026-12-04

## 概要

ミニ PC (Minisforum MS-02 Ultra) の x16 スロット 1 本から PCIe スイッチ PEX88048 で Tesla V100-PCIE-32GB を 2 枚 (各 PCIe 3.0 x16) つなぎ、Qwen4-35B-A3B UD-Q4_K_XL (36.2 GB、MTP 内蔵) を llama-split-bench で 262k コンテキストまで測った。
**短い文脈 (〜32k) では layer が、深くなるほど tensor が速く**、258k では tensor が prefill で 20%、decode で 24% 上回った。
llama.cpp の layer 分割は環境変数 `GGML_CUDA_P2P` が無いと GPU 間の直接転送 (P2P) を使わない。そこでこの変数を付けて測り直したが、短いプロンプトの prefill が 3〜6% 上がるだけで decode は変わらなかった。

## ハードウェア

| 項目 | 内容 |
|------|------|
| コンピュータ / マザーボード | Minisforum MS-02 Ultra |
| GPU | Tesla V100-PCIE-32GB × 2（VRAM 32 GB / 枚、compute capability 7.0） |
| GPU 接続 | 本体の PCIe x16 スロット → SlimSAS 8i × 2 → PEX88048 スイッチ（上流 Gen4 x16）→ 各 V100 は PCIe 3.0 x16（current = max）。NVLink なし。`nvidia-smi topo -m` は `PXB` |
| CPU | Intel Core Ultra 5 235HX（14 コア） |
| メモリ | DDR5 SO-DIMM 96 GB（32 GB × 2 + 16 GB × 2 の 4 枚挿し。定格 4800 / 5600 MT/s の混在で、動作は 3200 MT/s） |
| 電源 | GPU と PEX は be quiet! 850W から給電。電力制限は 2 枚とも 200 W（既定 250 W） |

## ソフトウェア環境

| 項目 | 内容 |
|------|------|
| OS | Ubuntu 26.04.1 LTS / カーネル 7.0.0-44-generic |
| GPU ドライバ | 580.196.07 |
| llama.cpp | v1.1.1 (commit 1579b02、表示は 1.1.1-dev build 1)、CUDA 12.8.1 + NCCL 2.25.1、sm_70 向けにビルド。Docker コンテナ内で実行 |

PEX88048 の ACS（P2P の要求を上流へ回す設定）が有効なままだと、GPU 間の P2P が Root Port の IOMMU で捨てられ、GPU が止まった（Xid 62）。
カーネルの起動オプション `pci=disable_acs_redir=pci:1000:c012` で PEX のポートだけ ACS の転送先変更を切って直した（CUDA samples の `p2pBandwidthLatencyTest` で片方向 13.2 GB/s、遅延 1.9 µs）。
`nvidia-smi topo -p2p` は直す前から「OK」と表示していたので当てにならない。

## ベンチマーク

### 条件

| 項目 | 内容 |
|------|------|
| ツール | llama-split-bench commit 7af72d4 |
| モデル | unsloth/Qwen4-35B-A3B-GGUF **UD-Q4_K_XL**（2 ファイル、計 36.2 GB、MTP head 内蔵） |
| 測定モード | layer / tensor（CUDA0,CUDA1）。単一 GPU は 32 GB に 36.2 GB が載らないため対象外。追加で layer + `GGML_CUDA_P2P=1`（`LAUNCH_PREFIX="env GGML_CUDA_P2P=1"`、実プロンプト補正なし） |
| ctx / stages | 262144 / 0,32000,64000,128000,196000,258000 |
| KV キャッシュ | q8_0 / q8_0 |
| 投機的デコード | `--spec-type draft-mtp --spec-draft-n-max 2`（内蔵 MTP head） |

その他の設定はツールの既定のままにした（`-fa on`、ubatch 既定、`--cache-ram 8192 --cache-idle-slots --cache-reuse 256`）。
ロード後の VRAM は layer 14.0 / 16.9 GiB、tensor 16.2 / 16.2 GiB。

### 結果

![結果](attachment/2026-12-04_231955_comparing_split_modes_and_layer_p2p_of_qwen4_35b_a3b_on_2x_tesla_v100_behind_pex88048/split-262k/split-bench-ja.png)

次の表は ladder の depth ごとの prefill / decode（t/s）。先頭 stage（depth 11）の prefill は 11 トークンのプロンプトによる artifact なので省いた。

| depth | layer prefill | tensor prefill | 差 | layer decode | tensor decode | 差 |
|--------|--------------|----------------|------|--------------|---------------|------|
| 11 | — | — | | 122.32 | 90.57 | −26% |
| 32,093 | 2,105.3 | 2,024.1 | −4% | 89.27 | 100.02 | +12% |
| 64,806 | 1,518.4 | 1,588.7 | +5% | 89.23 | 94.67 | +6% |
| 128,788 | 1,055.8 | 1,179.4 | +12% | 76.19 | 84.13 | +10% |
| 196,429 | 744.4 | 870.7 | +17% | 60.14 | 75.84 | +26% |
| 259,601 | 578.9 | 691.9 | +20% | 54.55 | 67.51 | +24% |

depth 0（新規プロンプト）の prefill は次のとおり。

| 目標 prompt_n | 実測 prompt_n | layer | tensor |
|----------------|----------------|-------|--------|
| 512 | 512 | 1,706.4 | 1,440.7 |
| 2,048 | 1,978 | 2,191.6 | 1,893.9 |
| 8,192 | 8,077 | 2,406.4 | 2,176.8 |

MTP の採択率は ladder 全体で layer 0.817（3,716 / 4,549）、tensor 0.778（3,647 / 4,688）だった。
depth 11 の decode の差（−26%）は採択率の差（layer 0.904、tensor 0.568）が大きく、分割方式の差とは言い切れない。
実プロンプト補正（tensor で 3 本）では decode が 75.7〜84.4 t/s、採択率が 0.40〜0.51 で、補正係数は 0.883 だった。

### layer 分割に `GGML_CUDA_P2P=1` を付けた場合

llama.cpp v1.1.1 の CUDA バックエンドは `GGML_CUDA_P2P` が設定されたときだけ `cudaDeviceEnablePeerAccess` を呼ぶ。
tensor 分割の AllReduce は NCCL が行い、NCCL は自分で P2P を使う（`NCCL_DEBUG=INFO` で `via P2P/direct pointer` を確認）。
したがって上の layer の値は、GPU 間の受け渡しが CPU 側のメモリを経由した値になる。

![layer + P2P](attachment/2026-12-04_231955_comparing_split_modes_and_layer_p2p_of_qwen4_35b_a3b_on_2x_tesla_v100_behind_pex88048/layer-p2p-262k/split-bench-ja.png)

| depth | layer prefill | + P2P | 差 | layer decode | + P2P | 差 |
|--------|--------------|-------|------|--------------|-------|------|
| pp512 | 1,706.4 | 1,815.0 | +6.4% | | | |
| pp2048 | 2,191.6 | 2,276.5 | +3.9% | | | |
| pp8192 | 2,406.4 | 2,478.5 | +3.0% | | | |
| 32,093 | 2,105.3 | 2,154.3 | +2.3% | 89.27 | 89.16 | −0.1% |
| 64,806 | 1,518.4 | 1,529.6 | +0.7% | 89.23 | 89.80 | +0.6% |
| 128,788 | 1,055.8 | 1,064.6 | +0.8% | 76.19 | 75.96 | −0.3% |
| 196,429 | 744.4 | 751.1 | +0.9% | 60.14 | 59.92 | −0.4% |
| 259,601 | 578.9 | 580.7 | +0.3% | 54.55 | 54.38 | −0.3% |

採択数は P2P の有無で完全に同じ（3,716 / 4,549、temperature 0）なので、出力は同じで速度だけを比べられている。

### 所感

- **深い文脈ほど tensor 分割が有利**。64k から先は prefill・decode とも tensor が上回り、258k で prefill +20%・decode +24%。prefill の差は深さとともに開き、decode の差は 196k 以降で 2 割を超える
- **短い文脈（〜32k）の prefill は layer が速い**（depth 0 で 10〜16%）。短いプロンプト中心の使い方なら layer のほうが向く
- **layer 分割の P2P はほとんど効かない**。GPU 間で渡すのは層の出力だけで、PCIe 3.0 x16 の CPU 経由（約 7.6 GB/s）でも律速になっていない。効くのは短いプロンプトの prefill の 3〜6% だけ
- 計測中の最高温度はコア 66°C・HBM2 66°C。Xid・DMAR fault は 0
- 各 run は 1 回ずつなので、数 % の差は揺れの範囲かもしれない

## 添付

- split-262k（layer / tensor）: [run-info.json](attachment/2026-12-04_231955_comparing_split_modes_and_layer_p2p_of_qwen4_35b_a3b_on_2x_tesla_v100_behind_pex88048/split-262k/run-info.json)、results-layer.json・results-layer-pp0.json・results-tensor.json・results-tensor-pp0.json・results-real.json、argv-layer.txt・argv-tensor.txt、split-bench-ja.png・split-bench-en.png
- layer-p2p-262k（layer + `GGML_CUDA_P2P=1`）: [run-info.json](attachment/2026-12-04_231955_comparing_split_modes_and_layer_p2p_of_qwen4_35b_a3b_on_2x_tesla_v100_behind_pex88048/layer-p2p-262k/run-info.json)、results-layer-p2p.json・results-layer-p2p-pp0.json、argv-layer-p2p.txt、split-bench-ja.png・split-bench-en.png
