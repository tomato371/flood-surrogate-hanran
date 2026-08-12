# 洪水代理モデル（hanran サロゲート）操作マニュアル

このドキュメント1つで、**あなた一人で**最初から最後まで実行できるようにまとめています。
前半が「このプロジェクトは何をしているか」、後半が「実際の操作手順」です。

---

## 目次
1. このプロジェクトは何をしているか
2. 用語ミニ辞典
3. 必要な環境と確認方法
4. 全体の流れ（パイプライン）
5. いまの状態（どこまで済んでいるか）
6. 実行手順（コマンド集）
7. 結果の見方（数値と図）
8. 長時間ジョブの実行・確認・停止
9. 最後の仕上げ：正データ再生成
10. 困ったとき（トラブル対処）
11. ファイル一覧

---

## 1. このプロジェクトは何をしているか

### 背景と目的
2次元の洪水・氾濫シミュレータ **hanran**（C++、浅水流方程式）は正確ですが、1ケースの計算に約30分かかります。
多数のシナリオ評価・リアルタイム予測・最適化には遅すぎます。

そこで、**シミュレータの結果を学習した機械学習モデル（＝代理モデル／サロゲート）**を作り、
**同じ氾濫の時間変化を約80倍以上速く再現**できるようにするのが本プロジェクトです。

### 何を入力し、何を出力するか
- **変わる入力は「流入ハイドログラフ」だけ**（`tidal.txt`：破堤点から流れ込む水位の時間変化）。
  地形・破堤位置・計算領域はすべて固定です。
- **出力は氾濫の全時系列** `h, u, v (x, y, t)`：
  各セルの水深 `h`・流速 `u,v` を、10分間隔・72ステップ（=720分）にわたって。
- 計算格子は 25m メッシュ、404 × 548 セル。

### 2つのモデル
```
                         ┌─────────────────────────────────────────────┐
 ハイドログラフ ─┐       │  ① 時間発展オペレータ（U-Net）              │
 地形 DEM       ─┼──→   │  現在の状態＋地形＋流入 → 次の時刻の状態     │ ──→ h,u,v(x,y,t) 全時系列
 初期状態       ─┘       │  これを72回くり返して全時系列を生成（自己回帰）│       （≒シミュレータ、約80倍速）
                         └─────────────────────────────────────────────┘
                                                                          │
                         ┌─────────────────────────────────────────────┐ │
                         │  ② 超解像 downscaler                        │←┘
                         │  粗い格子の結果＋細かい地形 → 細かい結果     │ ──→ 高解像度の氾濫図
                         └─────────────────────────────────────────────┘
```

- **① オペレータ**：氾濫の物理（連続の式・運動方程式）を、シミュレータの出力から学習した
  ニューラルネット。U-Net という画像→画像の構造を使い、「いまの水深・流速の地図」＋「地形」＋
  「いまの流入量」から「次の時刻の地図」を予測。これを繰り返して動画のように氾濫を再現します。
- **② 超解像**：粗い解像度の氾濫図を、細かい地形（DEM）を手がかりに高解像度化するモデル。
  将来 25m → 5m の高解像度化に使う技術を、いまは手元データだけで検証しています
  （125m → 25m の「proxy（代用課題）」として）。

### いまの成績（手元データでの検証値）
- **オペレータ（U-Net）**：未知のハイドログラフに対し、水深誤差 **h-RMSE 0.032 m**、
  浸水域の一致度 **CSI 0.947**、到達時刻誤差 **約11分**。実用十分の精度。
- **超解像（U-Net）**：単純な拡大（bicubic）に比べ誤差を **97%削減**（10.8cm→0.27cm）。
- **速度**：72ステップの氾濫を CPU で約20秒（シミュレータ比 約80倍。GPU ならさらに高速）。

### 重要な注意（データについて）
現在の学習データ（50ケース）は、**修正前のバグがあった版のシミュレータ**で作られています。
物理としては自己整合なので「手法の構築・検証」には使えますが、**実運用モデルには
正しい版での再生成が必要**です（→ 第9章）。これがプロジェクト最後の工程です。

---

## 2. 用語ミニ辞典
| 用語 | 意味 |
|---|---|
| h, u, v | 水深(m)、x方向流速(m/s)、y方向流速(m/s) |
| ハイドログラフ | 破堤点から流入する水位の時間変化（`tidal.txt`） |
| DEM / 地形 | 標高データ（`grid.txt` に含まれる z） |
| オペレータ | 1ステップ先を予測するモデル（くり返して全時系列に） |
| 自己回帰（rollout） | 予測を入力に戻して次々と先を予測すること |
| h-RMSE | 水深の二乗平均平方根誤差（小さいほど良い、m） |
| CSI | 浸水域の的中度（0〜1、1が完全一致） |
| バックボーン | モデルの本体構造。`unet`（推奨）と `fno` の2種 |
| エポック | 学習データ全体を1周すること |

---

## 3. 必要な環境と確認方法

### すでに整っているもの（このPC）
- **Windows ネイティブの Python 3.10**
- `torch 2.4.1+cu124`（GPU/CUDA 対応）、`numpy`、`pandas`、`matplotlib`
- GPU：NVIDIA RTX 4060（8GB）

### 環境の確認（PowerShell を開いて実行）
```powershell
cd "D:\program\AE - Neural ODE - PINN\surrogate"
python -c "import torch, numpy, pandas, matplotlib; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```
→ `CUDA: True` と表示されれば GPU 学習が使えます（`False` でも CPU で動きますが遅くなります）。

### 端末（ターミナル）の開き方
- スタートメニューで「**PowerShell**」を検索して起動。
- 以降のコマンドは、**必ず最初に下記で作業フォルダへ移動**してから実行してください：
```powershell
cd "D:\program\AE - Neural ODE - PINN\surrogate"
```
> フォルダ名に空白があるので、パスは必ず `" "` で囲みます。

---

## 4. 全体の流れ（パイプライン）
```
 [生データ 50ケース]  →  ① build_cache.py  →  [cache/ 高速読込用]
                                                    │
                                                    ▼
                                          ② train.py（学習）  →  [runs/phase1/best.pt]
                                                    │
                          ┌─────────────────────────┼─────────────────────────┐
                          ▼                          ▼                          ▼
                  ③ evaluate.py（採点+図）   ④ infer.py（高速エミュ）   ⑤ superres.py（超解像）
```

---

## 5. いまの状態（どこまで済んでいるか）
- ✅ `cache/`：50ケース分のキャッシュは**作成済み**。
- ✅ `runs/phase1/best.pt`：オペレータ（U-Net）は**学習済み**（h-RMSE 0.032m / CSI 0.947）。
- ✅ `runs/superres_unet/best.pt`, `runs/superres_fno/best.pt`：超解像も**学習済み**。

つまり**いますぐ評価・推論（③④）は実行できます**。ゼロから作り直したい時だけ ①② を実行します。

---

## 6. 実行手順（コマンド集）

> すべて `cd "D:\program\AE - Neural ODE - PINN\surrogate"` の状態で実行します。

### ① キャッシュ生成（通常は不要。最初から作り直す時だけ）
生データの大量テキストを高速読込用に変換します。
```powershell
python build_cache.py
```
- 所要：約8分　／　出力：`cache\test1.npz` … `test50.npz`（計50個、約90MB）
- 成功の合図：最後に `DONE: 50 scenarios cached in ...s` と表示。

### ② オペレータ学習（メインのモデル）
```powershell
python train.py --backbone unet --epochs 40
```
- 所要：約1時間50分（GPU）　／　出力：`runs\phase1\best.pt`
- 画面に各エポックの `val h_RMSE` と `CSI` が出ます。**`*` 付きの行が最良モデル更新**で、その時点の
  モデルが `best.pt` に保存されます。最後に `DONE ... best val h_RMSE=...` が出れば完了。
- ヒント：途中で十分良くなったら `Ctrl + C` で止めても、それまでの `best.pt` は残っています。
- （任意）頑健性を上げたい場合：`python train.py --backbone unet --window 2 --pushforward --noise 0.01 --epochs 30`
- ※ `--backbone fno` も動きますが、本タスクでは U-Net が明確に上位（FNO は非推奨）。

### ③ 評価（採点＋図の出力）
```powershell
python evaluate.py --ckpt runs\phase1\best.pt --device cuda
```
- 所要：数分　／　出力：`runs\phase1\eval\` に図（`*_hmax.png` ほか）と `metrics.json`
- 画面に各テストシナリオと平均（`MEAN ...`）の指標が出ます。

### ④ 推論＝高速エミュレータ（任意のハイドログラフで氾濫を生成）
```powershell
python infer.py --ckpt runs\phase1\best.pt --tidal "D:\program\AE - Neural ODE - PINN\pinn-data\AE-pinn-break1\test3\data\tidal.txt" --init-from test3 --device cuda
```
- 出力：`runs\phase1\infer\prediction.npz`（予測した h,u,v）
- 画面に「何ステップを何秒で計算＝シミュレータ比◯◯倍」「最終浸水セル数」などが出ます。
- 別のハイドログラフを試すには `--tidal` のパスを別の `tidal.txt` に変えるだけ。
- シミュレータと同じ `out/k.txt` 形式で書き出したい時は末尾に `--export-txt` を追加。

### ⑤ 超解像（粗い→細かい）
```powershell
python superres.py --backbone unet --epochs 30
```
- 所要：約30分（GPU）　／　出力：`runs\superres_unet\best.pt` と `example.png`（4面比較図）
- `example.png` は「左：粗い入力／中：予測／右：真値／右端：誤差」。誤差がほぼ白＝高精度。
- FNO 版（将来の高解像度化向け）：`python superres.py --backbone fno --epochs 30`

---

## 7. 結果の見方（数値と図）

### 数値（小さいほど良い指標／大きいほど良い指標）
| 指標 | 意味 | 良い目安 |
|---|---|---|
| h-RMSE | 水深の誤差(m) | 0.03〜0.05m 以下なら良好 |
| CSI | 浸水域の的中度(0〜1) | 0.9以上で良好 |
| hmax_RMSE | 最大浸水深の誤差(m) | 小さいほど良い |
| arrival_MAE | 浸水到達時刻の誤差(分) | 10分前後なら良好 |

### 図（`runs\...\eval\` や `superres_*\example.png`）
- `*_hmax.png`：最大浸水深の「真値／予測／誤差」。灰色＝計算対象外（壁・領域外）。
- `*_curves.png`：時間ごとの誤差・CSI・水量の推移。
- `example.png`（超解像）：粗い入力がどれだけ鮮明化されたか。

---

## 8. 長時間ジョブの実行・確認・停止

学習（②⑤）は時間がかかります。あなたが操作する場合は次のいずれか：

### A. そのまま待つ（簡単）
コマンドを実行し、**PowerShell の窓を開いたまま**にしておく。進捗が画面に流れ、`DONE` で終了。

### B. ログに記録して放置（推奨）
```powershell
python train.py --backbone unet --epochs 40 *> train_log.txt
```
- 画面には出ず `train_log.txt` に記録されます。別の PowerShell で進捗を見るには：
```powershell
Get-Content "D:\program\AE - Neural ODE - PINN\surrogate\train_log.txt" -Tail 20 -Wait
```
（`-Wait` で追記をリアルタイム表示。見るのをやめるのは `Ctrl + C`。学習自体は止まりません）

### 停止のしかた
- 実行中の窓で **`Ctrl + C`**。それまでの `best.pt` は保存済みです。
- 窓を見失った／固まった時は、タスクマネージャーで `python.exe` を終了するか、PowerShellで：
```powershell
Get-Process python | Stop-Process -Force
```
> 注意：これは**すべての** python を止めます。他に python を使っていない時だけ実行してください。

---

## 9. 最後の仕上げ：正データ再生成（実運用モデルにする工程）

現在の50ケースは**バグ版シミュレータ**製です。正しい版で作り直すと実運用モデルになります（コード変更は不要）。

1. **再生成**：修正版の実行ファイル `run.exe`（`..\..\Desktop\test xxx\source\run.exe` にある修正済み版）を
   各 `test1..50\source\` に置いて実行し、`out\` を作り直す。
   - 安全のため、各ケースの既存 `out\` は `out_buggy\` に名前変更してから（非破壊）。
   - 50ケースを並列実行するバッチ駆動スクリプトが必要なら、担当（Claude）に依頼すると用意できます。
2. **キャッシュ削除**：`cache\` フォルダを空にする（古いデータを消す）。
   ```powershell
   Remove-Item "D:\program\AE - Neural ODE - PINN\surrogate\cache\*" -Force
   ```
3. **再学習**：`python build_cache.py` → `python train.py --backbone unet --epochs 40`
   → これで正しい物理に基づくオペレータ完成。

---

## 10. 困ったとき（トラブル対処）

| 症状 | 対処 |
|---|---|
| `CUDA out of memory` | バッチを小さく：学習に `--batch 2` を追加。それでも出れば `--base 24`。 |
| `python` が見つからない | Python のインストール先を確認。スタートメニューの「Python 3.10」付属の端末でも可。 |
| パスのエラー | パスを必ず `" "` で囲む。空白・全角文字に注意。 |
| `--ckpt ... not found` | 先に学習（②）を済ませる。`runs\phase1\best.pt` の有無を確認。 |
| 図が出ない／壊れる | `python -c "import matplotlib"` が通るか確認。 |
| 学習が遅すぎる | `CUDA: True` か確認（第3章）。`False` なら GPU が使われていない。 |
| 途中で止めたい | 実行中の窓で `Ctrl + C`。 |

---

## 11. ファイル一覧（`surrogate\` フォルダ）
| ファイル | 役割 |
|---|---|
| `dataset.py` | データ読込・前処理・キャッシュ・正規化（土台。直接は実行しない） |
| `build_cache.py` | ① 50ケースのキャッシュ生成 |
| `model.py` | モデル定義（U-Net / FNO）。直接は実行しない |
| `train.py` | ② オペレータ学習 |
| `evaluate.py` | ③ 評価（指標＋図） |
| `infer.py` | ④ 高速エミュレータ |
| `superres.py` | ⑤ 超解像 |
| `run_phase2.sh` | （参考）安定化学習の一括スクリプト（Git Bash 用） |
| `README.md` | 技術メモ（英語・簡潔版） |
| `MANUAL.md` | 本書（日本語・詳細版） |
| `cache\` | 変換済みデータ（自動生成） |
| `runs\` | 学習結果（`best.pt`）と図（自動生成） |

---

### まとめ（最短の使い方）
```powershell
cd "D:\program\AE - Neural ODE - PINN\surrogate"
# 既に学習済みなので、まずは評価と推論を試す：
python evaluate.py --ckpt runs\phase1\best.pt --device cuda
python infer.py --ckpt runs\phase1\best.pt --tidal "D:\program\AE - Neural ODE - PINN\pinn-data\AE-pinn-break1\test3\data\tidal.txt" --init-from test3 --device cuda
```
これで「学習済みモデルで氾濫を高速予測 → 図と数値を確認」までを一人で回せます。
```
