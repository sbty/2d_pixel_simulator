# AGENTS.md

このリポジトリ（pixel3d）で作業するエージェント向けの指示書。詳細な手順と作例は `README.md`、見た目の基準は `docs/ART_DIRECTION.md` が正。食い違いを見つけたら、推測で進めず、実ファイルと生成結果で確認してからドキュメントも直すこと。

## 目的と供給先

- 画像から3Dメッシュを作り、自動リグとアニメーションを付け、ドット絵スプライト化する素材生成パイプライン。
- 主な供給先はゲーム側リポジトリ `2dsandbox_mvp`（Dwarf Delver Lab）。生成した決定版は `out/game/` からゲーム側の `src/assets/game/` へコピーして使う。
- ゲーム側の描画コードは、シートのセルサイズ・コマ数・並びに依存している。素材側だけで並びを変えない。変える場合はゲーム側の対応コードと両リポジトリの `AGENTS.md` も同じ作業範囲で更新する。
- Noitaを参照するのは、暗い洞窟・低解像度ピクセル・粒子・発光といった原則だけ。固有のキャラクター、アセット、UI、地形パターンは複製しない。

## 構成とツールの役割

| パス | 役割 |
|---|---|
| `TripoSR/` | 外部リポジトリ。頂点カラー付き3Dメッシュ生成。Git管理外 |
| `Hunyuan3D-2/` | 外部リポジトリ。Hunyuan3D-2miniの形状生成。Git管理外 |
| `blender/` | Blender 4.5 LTSポータブル版。Git管理外 |
| `out/` | 生成結果。Git管理外 |
| `tools/gen_image.py` | SDXL base 1.0で入力画像を生成 |
| `tools/hunyuan_shape.py` | Hunyuan3D-2miniで色なし形状メッシュを生成 |
| `tools/inspect_mesh.py` | メッシュ統計と正面・側面プレビュー画像を出す |
| `tools/make_dwarf.py` | 基本図形のTポーズ検証用ドワーフを生成 |
| `tools/rig_animate.py` | 人型メッシュの自動リグ（`--cape` で3関節マント、`--merchant-pack` で商人用背負い袋＆ランタン付与可）とアクション生成 |
| `tools/render_sprites.py` | メッシュ／リグ済み `.blend` を複数方向の低解像度スプライトとしてレンダリング |
| `tools/pixelize.py` | レンダリング結果を減色・輪郭処理してスプライトシート化 |
| `tools/game_sheet.py` | 選んだコマを小さい固定セルへ詰めるゲーム用シート生成（`--sample crisp` でMedoidシャープ縮小可） |
| `tools/player_beige.hex` | ゲーム用主人公シート `player.png` 用の11色固定パレット（濃紺紫輪郭 `#1d1628` と合わせて計12色） |
| `tools/merchant_teal.hex` | ゲーム用商人シート `merchant.png` 用の固定パレット（濃紺紫輪郭 `#1d1628` と合わせて計13色） |
| `tools/draw_weapons.py` | 銃オーバーレイ `shotgun.png`（16×8px、原点 `(5, 4)`）を直接ドット絵で描く |
| `tools/draw_effects.py` | 弾・エフェクトを3Dを使わず直接ドット絵で描く |
| `tools/draw_terrain.py` | 地形タイル・液体アニメーション・地形破片を手続き生成 |
| `tools/pixel_ops.py` | `pixelize.py` と `game_sheet.py` が共有するパレット・整理・輪郭処理。単体CLIではない |

## 環境と専用venv

外部ツールごとにvenvが分かれている。使うPythonを間違えないこと。

| 用途 | Python | 備考 |
|---|---|---|
| TripoSR本体、`pixelize.py`、`game_sheet.py`、`draw_weapons.py`、`draw_effects.py`、`draw_terrain.py` | `TripoSR/.venv/Scripts/python` | torch 2.5.1+cu124 |
| `hunyuan_shape.py`、`inspect_mesh.py`、`gen_image.py` | `Hunyuan3D-2/.venv/Scripts/python` | torch 2.7.1+cu126 |
| `make_dwarf.py`、`rig_animate.py`、`render_sprites.py` | `./blender/blender.exe -b ... -P tools/<script>.py -- ...` | Blender内蔵Pythonで実行 |

構築時の既知の修正・固定を勝手に戻さないこと。

- TripoSRは `torchmcubes` が入らないため、`tsr/models/isosurface.py` にPyMCubesへのフォールバックが入っている。
- Hunyuan3D-2は、新しいtransformers / diffusersだと読み込みに失敗するため、`transformers==4.49.0`、`diffusers==0.32.2` に固定されている。
- SDXLはbase 1.0（CreativeML OpenRAIL++-M）＋fp16修正版VAEをCPUオフロードで使う。

## VRAM制約

想定環境はRTX 4050 Laptop 6GB。生成コマンドはこの範囲に収める。

- Hunyuan3D-2miniは1体10〜20秒、VRAMピーク約4GBが目安。不足時は `--offload` を付ける。細かくしたい場合の `--octree 380` はVRAMと相談する。
- TripoSRは1体数秒でVRAMも少ないが、専用venvで実行する。
- SDXLはCPUオフロード前提。大きなバッチや解像度変更を勝手に行わない。
- VRAM不足で失敗したら、設定を変えて再実行する前に、何を変えたかを報告に残す。

## よく使うコマンド

入力画像は背景透過PNGが理想。不透明な画像は自動で背景除去される。

```powershell
# TripoSR: 頂点カラー付き、Z-up
TripoSR\.venv\Scripts\python TripoSR\run.py input.png --output-dir out\triposr --model-save-format glb

# Hunyuan3D-2mini: 形状のみ（色なし）、Y-up
Hunyuan3D-2\.venv\Scripts\python tools\hunyuan_shape.py input.png --out out\hunyuan --faces 20000

# メッシュ確認
Hunyuan3D-2\.venv\Scripts\python tools\inspect_mesh.py out\hunyuan\input.glb
```

```bash
# 8方向レンダリング（正投影・トゥーン3段・AAなし・透過背景）
./blender/blender.exe -b --factory-startup -P tools/render_sprites.py -- out/hunyuan/chair.glb --out out/sprites/hy_chair

# 後処理（共通パレットで減色、孤立ピクセル除去、輪郭、シート化）
TripoSR/.venv/Scripts/python tools/pixelize.py out/sprites/hy_chair --colors 12

# キャラクターの自動リグ
./blender/blender.exe -b --factory-startup -P tools/rig_animate.py -- out/models/dwarf.glb --out out/rigs/dwarf.blend

# リグ済みキャラの全アクション・8方向レンダリング
./blender/blender.exe -b out/rigs/dwarf.blend -P tools/render_sprites.py -- --out out/sprites/dwarf --vcol-gamma 1.0
```

ゲーム用プレイヤーシート（`player.png`、2頭身・ベージュマント＋攻撃4コマ込み計12コマ）と近接ゴブリン（`goblin_melee.png`）の現行手順は次の形。コマ順を変える場合はゲーム側も合わせて直すこと。

```bash
./blender/blender.exe -b --factory-startup -P tools/rig_animate.py -- out/triposr/game_dwarf_chibi/0/mesh.glb --rot=-90,0,-90 --pickaxe R --prop-scale 1.0 --cape --cape-color "#5f5b4d" --collar-color "#504c40" --out out/rigs/game_player.blend
./blender/blender.exe -b out/rigs/game_player.blend -P tools/render_sprites.py -- --out out/sprites/game_player --yaws 80 --elev 0 --size 128 --clips idle walk air_up air_down hurt swing
TripoSR/.venv/Scripts/python tools/game_sheet.py out/sprites/game_player --yaw 80 --frames idle:0 walk:0 walk:2 walk:4 walk:6 air_up:0 air_down:0 hurt:0 swing:1 swing:3 swing:4 swing:6 --fit idle:0 walk:0 walk:2 walk:4 walk:6 --shift air_down:0=1,0 swing:3=-1,0 swing:4=-1,0 --cell 16x24 --cols 4 --sample crisp --alpha-cut 112 --min-luma 38 --palette tools/player_beige.hex --outline dark --outline-color "#1d1628" --brightness 1.5 --saturation 1.15 --contrast 1.25 --clean-passes 2 --despeckle 0.07 --out out/game/player.png

TripoSR/.venv/Scripts/python tools/game_sheet.py out/sprites/game_goblin_melee --frames idle:0 walk:0 walk:2 walk:4 walk:6 attack:2 attack:5 die:0 --fit idle:0 walk:0 walk:2 walk:4 walk:6 --cell 16x20 --cols 4 --sample crisp --alpha-cut 118 --posterize 3 --colors 6 --face --skin "#242a1a,#364024,#4e5c31,#68783f,#84964f" --outline dark --outline-color "#1d1628" --brightness 1.5 --saturation 1.25 --contrast 1.25 --max-luma 185 --clean-passes 2 --despeckle 0.08 --out out/game/goblin_melee.png

./blender/blender.exe -b --factory-startup -P tools/rig_animate.py -- out/triposr/game_merchant/0/mesh.glb --rot=-90,0,-90 --merchant-pack --out out/rigs/game_merchant.blend
./blender/blender.exe -b out/rigs/game_merchant.blend -P tools/render_sprites.py -- --out out/sprites/game_merchant --yaws 80 --elev 0 --size 128 --clips idle
TripoSR/.venv/Scripts/python tools/game_sheet.py out/sprites/game_merchant --yaw 80 --frames idle:0 idle:2 idle:4 idle:6 --fit idle:0 idle:2 idle:4 idle:6 --cell 16x24 --cols 4 --sample crisp --alpha-cut 112 --min-luma 38 --palette tools/merchant_teal.hex --outline dark --outline-color "#1d1628" --brightness 1.45 --saturation 1.15 --contrast 1.25 --clean-passes 2 --despeckle 0.06 --out out/game/merchant.png
```

銃オーバーレイ・弾・エフェクトと地形は直接描く。

```bash
TripoSR/.venv/Scripts/python tools/draw_weapons.py --out out/game
TripoSR/.venv/Scripts/python tools/draw_effects.py --out out/game
TripoSR/.venv/Scripts/python tools/draw_terrain.py --out out/game
```

## ハマりどころ

- TripoSR出力はZ-upで正面がずれている。`rig_animate.py` / `render_sprites.py` では `--rot=-90,0,-90` を付ける。負の値は `--rot -90,0,-90` ではなく `=` でつなぐ。
- `rig_animate.py` の入力は、回転補正後に「TポーズまたはAポーズ・正面-Y・直立」であること。腕が体にぴったり付いた画像は腕を検出できない。生成時は `A-pose, arms spread out away from the body` を入れる。
- 武器やマントは入力画像に描かせない。3D化で腕・脚と融合してリグが崩れるため、武器は `--club`、`--pickaxe`、`--stone`、マントは `--cape`（`--cape-color`、`--collar-color`）で別パーツとして付ける。右向きで手前に見える手は `R`。
- `--club` は素手の `swing` を `attack` に置き換え、`--stone` は `throw` に置き換える。`--pickaxe` は持たせるだけで `swing` が残る。
- TripoSR由来の頂点カラーは `--vcol-gamma 2.2` が既定。仕様準拠のglTFや `make_dwarf.py` の色は `--vcol-gamma 1.0`。
- 横スクロール用の向きは `--yaws 90` が右向き、`--yaws 270` が左向き。反対向きはゲーム側で左右反転する。なお `README.md` の横スクロール例には `--yaws 270` のまま「右向きのみ」と読める箇所があり、本文の説明と食い違う。使う前にプレビューで向きを確認すること（要確認）。
- TripoSRは上半身が足より後ろに来やすいため、`rig_animate.py` は既定で重心補正を行う。補正量はログの `balance:` 行に出る。元の姿勢に戻す場合だけ `--no-balance` を使う。
- 大きな耳など、肩から垂れる部品は腕と誤判定されやすい。リグ結果はプレビューで必ず確認する。

## 出力仕様とゲーム側との契約

### 8方向スプライト

- 方向0がモデルの正面。方向が増えるごとに、上から見て反時計回りに `360 / dirs` 度ずつ回る。8方向なら45°刻み。
- カメラと光源は固定し、モデル側を回すため、陰影の向きは全方向で同じ。
- 全スプライトは共通の外接矩形で切り詰められ、位置合わせは保たれる。切り詰めたくない場合だけ `--no-trim` を使う。
- `pixelize.py` は `raw/*.png` と `meta.json` を読み、`sprites/`、`sheet.png`、`sheet.json`、`preview.png` を出す。正確なファイル名とシートの行列の意味は、実行前に `tools/pixelize.py` 冒頭の説明と生成された `sheet.json` で確認すること。`README.md` の古い説明と食い違う場合がある（要確認）。

### ゲーム用シート

- 出力先は `out/game/`。決定版だけをゲーム側 `src/assets/game/` へコピーする。
- プレイヤーシート `player.png` は16×24セル、4列×3行（64×72px、足裏22行目）。現行コマ順は `0 待機、1〜4 歩き、5 上昇、6 落下、7 被弾、8〜11 攻撃`（`swing:1, 3, 4, 6`）。コマ順を変える場合はゲーム側 `src/render.ts` の `playerFrame` と両 `AGENTS.md` も同時更新する。
- 商人シート `merchant.png` は16×24セル、4列×1行（64×24px、足裏22行目）。現行コマ順は `0〜3 待機ループ`（`idle:0, 2, 4, 6`）。
- 近接ゴブリンシート `goblin_melee.png` は16×20セル、4列×2行（64×40px、足裏18行目）。現行コマ順は `0 待機、1〜4 歩き、5〜6 攻撃、7 被弾（die:0）`。
- 銃オーバーレイ `shotgun.png` は実寸16×8px（右向き水平構え、グリップ回転原点 `(5, 4)`、ゲーム側の表示倍率 `characterScale` と同じ2倍 = 32×16px）。
- `game_sheet.py` は `--frames` の順に左上から並べ、同じ名前の `.json` にコマ名と矩形を書く。`--fit` のコマで大きさと位置を決めるため、`--fit` を変えると既存コマの縮尺や足元位置まで変わる可能性がある。変更前後で比較すること。
- 16px級キャラでは異素材平均縮小によるにじみを避けるため `--sample crisp`（アルファは面積平均、色はOKLab Medoid）と限定パレット（12〜18色程度）＋濃紺紫輪郭（`--outline dark --outline-color "#1d1628"`）または引き締めた色付き輪郭（`--outline selective`）を使う。省略時は従来互換（`--sample box`、`--outline selective`）。
- 地形タイルは各16×16、シートは8×8タイル。並びは `0-15 中央、16-23 上端、24-31 下端、32-39 左端、40-47 右端、48-55 外角、56-59 内角、60-63 破損面`。空気側は透明で、輪郭はタイル境界で2px内側に揃う。
- エフェクトや弾のシートも、セルサイズとコマ順を変えたらゲーム側の対応表を同時に直す。サイズ・コマ数・並び・`.json` 形式は、理由なく変えない。

## 見た目の確認

- 生成したら、プレビュー画像を等倍（ゲームと同じ）と4倍の両方で目視確認してから渡す。等倍で読めなければ不合格。
- 暗い背景（`#0b0a10` 前後）の上で確認する。地形は `terrain_preview.png` で、タイル格子が見えないか、つながりが自然かを見る。
- キャラはシルエットと色面の読みやすさを最優先し、頭・顔/髭・マント・道具が等倍で判別できるか確認する。色数は12〜18色程度の階段陰影とし、輪郭は黒ベタ（`#000000`）ではなく暗い背景で埋もれない濃紺紫（`#1d1628` 前後）または色付き輪郭とする。半透明はエフェクト・液体・煙・グローに限る。
- 確認できなかった生成物を完成扱いにしない。未確認事項は報告に明記する。

## ライセンス注意

- TripoSR: MIT。制約なし。
- Hunyuan3D-2: Tencent Hunyuan 3D 2.0 Community License。**EU・英国・韓国では生成物の使用・表示も不可**。月間アクティブユーザー100万超は別途許諾が必要。全世界配信するゲームの素材に使う場合は要確認。
- SDXL base 1.0: CreativeML OpenRAIL++-M。商用可だが、利用条件は必要に応じて再確認する。
- どのツールで作った素材かを、ゲーム側へ渡すときに分かるようにしておく。特にHunyuan3D-2由来の素材は、配布範囲の判断に影響する。

## 決まり

- `out/`、`blender/`、`Hunyuan3D-2/`、`TripoSR/` はコミットしない。`.gitignore` の除外を勝手に外さない。
- シークレット、モデル重み、巨大な生成物をリポジトリに入れない。
- ドキュメントとUI文字列は日本語にする。
- 生成したらプレビューで目視確認してから渡す。未検証の素材を完成扱いにしない。
- 依存関係やvenvの固定バージョンを変える場合は、理由と影響を先にユーザーへ確認する。
- 両リポジトリに跨る変更では、素材側PRとゲーム側PRの依存関係・マージ順を両方のPR本文に書く。
