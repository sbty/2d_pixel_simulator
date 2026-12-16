# pixel3d

画像 → 3D メッシュ生成（ローカル, RTX 4050 Laptop 6GB 想定）。ドット絵化パイプラインの前段。

## 構成

| ディレクトリ | 中身 |
|---|---|
| `TripoSR/` | TripoSR（MIT）。専用 venv: `TripoSR/.venv`（torch 2.5.1+cu124） |
| `Hunyuan3D-2/` | Hunyuan3D-2mini の形状生成のみ。専用 venv: `Hunyuan3D-2/.venv`（torch 2.7.1+cu126） |
| `tools/` | 自作スクリプト |
| `out/` | 生成結果 |

## 使い方

```powershell
# TripoSR: 頂点カラー付き, Z-up, 1体 数秒, VRAM 少
TripoSR\.venv\Scripts\python TripoSR\run.py input.png --output-dir out\triposr --model-save-format glb

# Hunyuan3D-2mini: 形状のみ(色なし), Y-up, 1体 10-20秒, VRAM ピーク約 4GB
Hunyuan3D-2\.venv\Scripts\python tools\hunyuan_shape.py input.png --out out\hunyuan --faces 20000
#   VRAM 不足時は --offload、細かくしたい時は --octree 380

# メッシュの統計とプレビュー画像 (*.preview.png)
Hunyuan3D-2\.venv\Scripts\python tools\inspect_mesh.py out\hunyuan\input.glb
```

入力画像は背景透過 PNG が理想。不透明なら自動で背景除去する。

## ドット絵スプライト化（8 方向）

Blender 4.5 LTS のポータブル版が `blender/` にある（git 管理外の想定）。

```bash
# 1) レンダリング: 正投影・トゥーン 3 段・AA なし・透過背景で 64px x 8 方向
./blender/blender.exe -b --factory-startup -P tools/render_sprites.py -- out/hunyuan/chair.glb --out out/sprites/hy_chair
#   TripoSR の出力は Z-up で正面がずれているので  --rot=-90,0,-90  を付ける（負の値は = でつなぐ）
#   主なオプション: --size 64  --dirs 8  --elev 30(0 で真横)  --color '#c8c8c8'(色なしメッシュ用)
#                   --anim(アニメーション全フレーム)  --shadows  --vcol-gamma 2.2(仕様準拠の glTF なら 1.0)

# 2) 後処理: 全方向共通パレットで減色 → 孤立ピクセル除去 → 1px 輪郭線 → シート化
TripoSR/.venv/Scripts/python tools/pixelize.py out/sprites/hy_chair --colors 12
#   --palette pal.hex で固定パレット, --outline shade|dark|none
```

出力: `sprites/<clip>_d<角度>_f<番号>.png`、`sheet.png` + `sheet.json`（行 = アクション×方向, 列 = フレーム）、
`preview.png`（各アクションの 1 フレーム目, 4 倍）、`<clip>.gif`（8 方向を並べたアニメ）。
全スプライトは共通の外接矩形で切り詰める（位置合わせは保たれる。`--no-trim` で 64px のまま）。
方向 0 がモデルの正面で、45° ごとに上から見て反時計回りに回る。カメラと光源は固定なので、陰影は全方向で同じ向き。

## キャラクター（リグ + アニメーション）

```bash
# 0) 検証用ドワーフ（基本図形で組んだ T ポーズ, 頂点カラー付き）
./blender/blender.exe -b --factory-startup -P tools/make_dwarf.py -- --out out/models/dwarf.glb

# 1) 自動リグ + 待機 / 歩き / ジャンプ / 振り（素手）のアクション → .blend
./blender/blender.exe -b --factory-startup -P tools/rig_animate.py -- out/models/dwarf.glb --out out/rigs/dwarf.blend
#   入力は「T / A ポーズ・正面 -Y・直立」。TripoSR 出力なら --rot=-90,0,-90

# 生成画像からの例（SDXL → TripoSR → リグ → スプライト）
TripoSR/.venv/Scripts/python TripoSR/run.py out/images/dwarf_3.png --output-dir out/triposr/dwarf --model-save-format glb
./blender/blender.exe -b --factory-startup -P tools/rig_animate.py -- out/triposr/dwarf/0/mesh.glb --rot=-90,0,-90 --out out/rigs/sdxl_dwarf.blend
./blender/blender.exe -b out/rigs/sdxl_dwarf.blend -P tools/render_sprites.py -- --out out/sprites/sdxl_dwarf
TripoSR/.venv/Scripts/python tools/pixelize.py out/sprites/sdxl_dwarf --colors 16

# 2) 全アクション x 8 方向をレンダリング（カメラは全フレームに合わせて固定 = 足元が揃う）
./blender/blender.exe -b out/rigs/dwarf.blend -P tools/render_sprites.py -- --out out/sprites/dwarf --vcol-gamma 1.0
#   --clips idle walk で一部だけ。make_dwarf の色は仕様準拠なので --vcol-gamma 1.0、TripoSR 由来なら既定の 2.2

# 3) 後処理
TripoSR/.venv/Scripts/python tools/pixelize.py out/sprites/dwarf --colors 16
```

リグの仕組み: メッシュ表面のサンプル点から腕・股（脚の間の隙間）を推定して骨を置く。
腕は正面シルエットから探す。シルエットを格子にし、細い部分を消すオープニング処理（幅約 0.19 以下が消える）で胴体だけを残し、
腰より上で消えた左右の部分を腕とみなして直線を当てはめる（腕が胴体に触れていても見つかる）。
腕が水平から 15° 以上下向きなら A ポーズとしてこの腕軸を使い、それより水平に近い・見つからない場合は T ポーズとみなして最も幅の広い高さを腕の高さとする。
腕が体にぴったり付いた画像は検出できないので、生成時に「A-pose, arms spread out away from the body」を入れる。
ウェイトは Blender のボーンヒートを試し、失敗したら「腕・脚・胴の領域分け（肩と股関節はなめらかに混ぜる）＋骨からの距離」で付ける。
粗いメッシュは長い辺を細分割してから付ける（関節で面が伸びて膜になるのを防ぐ）。
ポーズは「骨の向き」をベクトルで指定し、しゃがみは脚の角度から腰の下げ幅を計算して足を床に保つ。

## 横スクロール用（真横・右向きのみ）

```bash
./blender/blender.exe -b out/rigs/side_miner.blend -P tools/render_sprites.py -- --out out/sprites/side_miner --yaws 270 --elev 0
TripoSR/.venv/Scripts/python tools/pixelize.py out/sprites/side_miner --colors 16
```

`--yaws` で描く向きを角度で指定する（**90 = 右向き, 270 = 左向き**）。反対向きはゲーム側で左右反転すればよい。
（以前この README は 270 を右向きと書いていた。`side_*` / `goblin_*` / `chibi_*` の作例は実際には左向き。）
作例: `out/sprites/side_{warrior,miner,lady}`（元画像は `out/images/side2_warrior_7.png`, `side2_miner_7.png`, `side_lady_4.png`）。

### こん棒持ち（ゴブリン）

```bash
./blender/blender.exe -b --factory-startup -P tools/rig_animate.py -- out/triposr/goblin/0/mesh.glb --rot=-90,0,-90 --club L --out out/rigs/goblin_green.blend
```

`--club L`（または `R`）でその手の骨に木のこん棒（Blender で作る別パーツ）を付け、素手の振り `swing` の代わりに
片手で振りかぶって振り下ろす `attack` を作る。武器は画像に描かせない（3D 化で腕と融合してリグが崩れるため）。
作例: `out/sprites/goblin_{green,bandit,soldier}`（元画像は `out/images/goblin_green_3.png`, `goblin_bandit_3.png`, `goblin_soldier_4.png`）。
これら3体は重心補正（下記）を入れる前のもの。

### 重心補正・2.5 頭身

TripoSR は正面画像から奥行きを推定するため、上半身が足より後ろに来やすい（真横から見ると反って見える）。
rig_animate.py は既定で、高さ 0.3 より上の表面の重心が足の真上に来るよう、メッシュを前方へせん断する（足元は動かない）。
補正量はログの `balance:` 行に出る。元の姿勢のままにしたい場合は `--no-balance`。

2.5 頭身は「cute chibi goblin, 2.5 heads tall, big head, short stubby body and legs, standing upright with straight legs」で生成し、
ネガティブに「crouching, bent knees, hunched」を入れた。大きな耳は腕と誤判定されやすいので、肩から内向きに垂れる部品は腕の候補から除く。
腕が胴体に付いている画像（`chibi_goblin_a_*`）は判定できなかった。
作例: `out/sprites/chibi_{helmet,redcap}`（元画像は `out/images/chibi_goblin_b_3.png`, `chibi_goblin_b_4.png`）。

## ゲーム用の小さいシート（固定セル）

```bash
# 主人公（2頭身・くすんだベージュマント＋黒服＋茶系ブーツ＋つるはし、16x24セル×12コマ、12色 Style B）
# 元画像: out/images/game_dwarf_chibi_21.png（SDXL、武器・マントなしAポーズ）→ TripoSR（MIT）で out/triposr/game_dwarf_chibi/0/mesh.glb
./blender/blender.exe -b --factory-startup -P tools/rig_animate.py -- out/triposr/game_dwarf_chibi/0/mesh.glb --rot=-90,0,-90 --pickaxe R --prop-scale 1.0 --cape --cape-color "#5f5b4d" --collar-color "#504c40" --out out/rigs/game_player.blend
./blender/blender.exe -b out/rigs/game_player.blend -P tools/render_sprites.py -- --out out/sprites/game_player --yaws 80 --elev 0 --size 128 --clips idle walk air_up air_down hurt swing
TripoSR/.venv/Scripts/python tools/game_sheet.py out/sprites/game_player --yaw 80 \
    --frames idle:0 walk:0 walk:2 walk:4 walk:6 air_up:0 air_down:0 hurt:0 swing:1 swing:3 swing:4 swing:6 \
    --fit idle:0 walk:0 walk:2 walk:4 walk:6 --shift air_down:0=1,0 swing:3=-1,0 swing:4=-1,0 \
    --cell 16x24 --cols 4 --sample crisp --alpha-cut 112 --min-luma 38 \
    --palette tools/player_beige.hex --outline dark --outline-color "#1d1628" \
    --brightness 1.5 --saturation 1.15 --contrast 1.25 --clean-passes 2 --despeckle 0.07 \
    --out out/game/player.png

# 近接ゴブリン（主人公と同じMedoidシャープ縮小＋階段陰影＋濃紺紫輪郭に統一、16x20セル×8コマ、13色）
TripoSR/.venv/Scripts/python tools/game_sheet.py out/sprites/game_goblin_melee \
    --frames idle:0 walk:0 walk:2 walk:4 walk:6 attack:2 attack:5 die:0 \
    --fit idle:0 walk:0 walk:2 walk:4 walk:6 --cell 16x20 --cols 4 \
    --sample crisp --alpha-cut 118 --posterize 3 --colors 6 \
    --face --skin "#242a1a,#364024,#4e5c31,#68783f,#84964f" \
    --outline dark --outline-color "#1d1628" \
    --brightness 1.5 --saturation 1.25 --contrast 1.25 --max-luma 185 \
    --clean-passes 2 --despeckle 0.08 --out out/game/goblin_melee.png

# 商人（2頭身・深青緑フード＋背負い袋＆寝袋ロール＋手持ちランタン、16x24セル×待機4コマ、13色）
# 元画像: out/images/game_merchant_11.png（SDXL）→ TripoSR（MIT）で out/triposr/game_merchant/0/mesh.glb
./blender/blender.exe -b --factory-startup -P tools/rig_animate.py -- out/triposr/game_merchant/0/mesh.glb --rot=-90,0,-90 --merchant-pack --out out/rigs/game_merchant.blend
./blender/blender.exe -b out/rigs/game_merchant.blend -P tools/render_sprites.py -- --out out/sprites/game_merchant --yaws 80 --elev 0 --size 128 --clips idle
TripoSR/.venv/Scripts/python tools/game_sheet.py out/sprites/game_merchant --yaw 80 \
    --frames idle:0 idle:2 idle:4 idle:6 --fit idle:0 idle:2 idle:4 idle:6 \
    --cell 16x24 --cols 4 --sample crisp --alpha-cut 112 --min-luma 38 \
    --palette tools/merchant_teal.hex --outline dark --outline-color "#1d1628" \
    --brightness 1.45 --saturation 1.15 --contrast 1.25 --clean-passes 2 --despeckle 0.06 \
    --out out/game/merchant.png

# 銃オーバーレイ（16x8px、右向き水平構え、グリップ回転原点 (5, 4)、表示倍率2倍=32x16px、9色）: 3Dを使わず直接ドットで描く
TripoSR/.venv/Scripts/python tools/draw_weapons.py --out out/game
# 他に --stamp コマ=x,y（投石用の石を描く）や、従来互換の --sample box / --outline selective も利用可

# 弾・エフェクト: 3D を使わず直接ドットで描く
TripoSR/.venv/Scripts/python tools/draw_effects.py --out out/game

# 地形タイル・液体・地形の破片: 同じく直接描く（--seed で別の柄）
TripoSR/.venv/Scripts/python tools/draw_terrain.py --out out/game
```

`rig_animate.py` は通常のアクションに加えて 1 ポーズのアクション `air_up`（脚を縮める）, `air_down`（脚を下へ伸ばす）, `hurt`（後ろへ反る）,
`die`（後ろへ倒れる）を作る。`--cape` を付けると肩掛け＋3関節（`cape_1..3`）のマントメッシュを追加し、歩きで揺れ、`air_up` で斜め下後方へ引き、`air_down`（落下）と `swing`（振り下ろし）で後方〜斜め上へ大きく広がる。`--merchant-pack` を付けると背中の革背負い袋＆寝袋ロールと前手の発光ランタン・腰の金貨袋を付与する。マントや大きな荷物も武器と同様に元画像には描かせず Blender 側で付ける（3D 化で腕や脚と融合するのを防ぐため）。
小道具は `--club` / `--pickaxe` / `--stone`（手は L / R、右向きで手前に見えるのは R）、大きさは `--prop-scale`。
`--stone` を付けると振りの代わりに投擲 `throw`（0 構え, 1 振りかぶり, 2 リリース, 3 戻り）を作る。
見た目の方針は [docs/ART_DIRECTION.md](docs/ART_DIRECTION.md)（Noita 寄り: 暗い洞窟、発光・半透明のエフェクト、格子の見えない地形、キャラは色面と輪郭がくっきり読める 12〜18 色ドット絵）。
`game_sheet.py` は `--sample crisp` でアルファ輪郭のみ面積平均・色は各窓の OKLab Medoid（代表ピクセル）を取ることで縮小時の異素材色にじみを防ぐ（省略時は従来互換の `box`）。`--frames clip:番号` の順に左上から並べ、`<out>.json` にコマ名と矩形を書く。

出力は `out/game/`。作例の元画像は `game_dwarf_chibi_21.png`（現行2頭身マント主人公、旧版は `game_dwarf2_4.png`）, `game_merchant_11.png`（2頭身深青緑フード商人）, `game_goblin_melee_5.png`, `game_goblin_thrower_1.png`。

地形タイルの並び（各 8x8 タイル）: 0-15 中央, 16-23 上端, 24-31 下端, 32-39 左端, 40-47 右端,
48-55 外角（TL TL TR TR BL BL BR BR）, 56-59 内角（TL TR BL BR）, 60-63 破損面。空気側は透明で、輪郭はタイル境界で 2px 内側に揃えてあるので
同じ種類どうし・端と角が継ぎ目なくつながる。各 .json にタイル名と番号、`terrain_preview.png` に全素材で組んだ洞窟の確認画像。

## 画像生成（SDXL）

```bash
Hunyuan3D-2/.venv/Scripts/python tools/gen_image.py "prompt" --out out/images/name --seeds 1 2 3 4
```

SDXL base 1.0（CreativeML OpenRAIL++-M, 商用可）+ fp16 修正版 VAE。CPU オフロードで 6GB に収まる。

## 構築時に入れた修正・固定

- TripoSR: `torchmcubes`（要ネイティブビルド）が入らないため、`tsr/models/isosurface.py` に PyMCubes へのフォールバックを追加。
- Hunyuan3D-2: 新しい transformers / diffusers だと読み込みに失敗するため `transformers==4.49.0`, `diffusers==0.32.2` に固定。

## ライセンス注意

- TripoSR: MIT。制約なし。
- Hunyuan3D-2: Tencent Hunyuan 3D 2.0 Community License。**EU・英国・韓国では生成物の使用・表示も不可**。
  月間アクティブユーザー 100 万超は別途許諾が必要。全世界配信するゲームの素材に使う場合は要確認。
