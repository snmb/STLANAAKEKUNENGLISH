# STL Hole Tool

Version: 0.0.2

3D プリンター向け STL に、CLI または Windows デスクトップ GUI から穴・ポケットを追加する MVP です。

この MVP は STL を読み込み時に mm へ統一し、加工済み STL を Binary STL で保存します。STL 自体には単位情報がないため、`--unit-mode mm|inch|custom` で入力座標の扱いを明示してください。

## 1. 推奨する技術スタック

MVP:

- Python 3.12
- NumPy
- 自前 STL ASCII/Binary reader/writer
- CLI first: `python -m stl_hole_tool`
- GUI: PySide6 desktop app. ブラウザ、localhost、Web サーバーは使いません。

次段階:

- Robust boolean: Manifold 系、CGAL 系、OpenCascade 系のいずれかを C++/Rust/Python binding で採用
- SDF/voxel fallback: 複雑なスキャン STL や壊れたメッシュ向け
- GUI: Python + Qt/PySide + VTK/PyVista または C++/Qt
- 大規模 STL: BVH/AABB tree、局所再メッシュ、進捗表示、キャンセル、メモリ上限

理由:

- STL 読み書きと CLI は Python で短期間に検証しやすい
- 本番品質のメッシュ差分は自前実装より、検証済み robust boolean ライブラリへ寄せるべき
- STL は単位を持たないので、アプリ内部では mm に統一し、入力スケールを明示する
- 規格値はコードに直書きせず、JSON データとして差し替えられるようにする

## 2. リポジトリ構成

```text
stl-hole-tool/
  pyproject.toml
  README.md
  requirements-gui.txt
  STLHoleTool.py
  STLHoleTool.spec
  src/stl_hole_tool/
    engine.py
    cli.py
    stl_io.py
    mesh.py
    shapes.py
    boolean.py
    gui/
      app.py
      viewer.py
    data/
      metric_threads.json
      inch_threads.json
      metric_clearance_holes.json
      hex_nuts.json
      magnet_presets.json
      printer_profiles.json
  scripts/
    make_samples.py
    build_exe.ps1
  samples/
    cube_20mm.stl
    sphere_30mm.stl
  tests/
```

## 3. 実装手順

1. STL 読み込み、メッシュ診断、Binary STL 保存
2. 円筒カッターを生成し、丸穴と磁石ポケットを加工
3. 六角柱カッターを生成し、六角ナットポケットを加工
4. 60 度ねじ近似カッターを生成し、M1-M10 と UNC/UNF の内部ねじ穴を加工
5. 複雑 STL 向けに robust boolean と SDF fallback を追加
6. GUI を追加
7. テスト、README、サンプル、パッケージングを整備

## 4. MVP のコード

主要実装は以下です。

- `src/stl_hole_tool/stl_io.py`: ASCII/Binary STL 読み込み、Binary STL 保存
- `src/stl_hole_tool/mesh.py`: メッシュ表現、診断、サンプルメッシュ
- `src/stl_hole_tool/shapes.py`: 丸穴、六角ポケット、ねじ穴カッター
- `src/stl_hole_tool/boolean.py`: MVP の近似差分処理
- `src/stl_hole_tool/engine.py`: CLI と GUI が共通で呼ぶ処理 API
- `src/stl_hole_tool/cli.py`: CLI
- `src/stl_hole_tool/gui/app.py`: PySide6 GUI
- `src/stl_hole_tool/gui/viewer.py`: PySide6 内で完結する 3D ビュー

## 使い方

### CLI

この環境では bundled Python を使って、リポジトリ直下で実行できます。

```powershell
$env:PYTHONPATH = "src"
python -m stl_hole_tool samples/cube_20mm.stl outputs/cube_round.stl --hole round --diameter 4 --depth 8 --x 0 --y 0 --z 10 --normal 0 0 -1 --clearance 0
```

診断:

```powershell
$env:PYTHONPATH = "src"
python -m stl_hole_tool samples/cube_20mm.stl --diagnose
```

丸穴:

```powershell
python -m stl_hole_tool input.stl output.stl --hole round --diameter 3 --depth 8 --x 10 --y 20 --z 5 --normal 0 0 1 --clearance 0.2
```

M3 ねじ穴:

```powershell
python -m stl_hole_tool input.stl output.stl --hole metric-thread --size M3 --depth 8 --x 10 --y 20 --z 5 --normal 0 0 1 --clearance 0.15
```

磁石ポケット:

```powershell
python -m stl_hole_tool input.stl output.stl --hole magnet --preset 6x2mm --x 12 --y 30 --z 8 --normal 0 0 1
```

六角ナットポケット:

```powershell
python -m stl_hole_tool input.stl output.stl --hole hex-nut --size M4 --depth 3.5 --x 0 --y 0 --z 10 --normal 0 0 -1 --clearance 0.25
```

インチねじ:

```powershell
python -m stl_hole_tool input.stl output.stl --hole inch-thread --size "#6-32 UNC" --depth 6 --x 0 --y 0 --z 10 --normal 0 0 -1
```

入力 STL を inch として扱う:

```powershell
python -m stl_hole_tool input_inch.stl output_mm.stl --unit-mode inch --hole round --diameter 4 --through --x 0 --y 0 --z 0 --normal 0 0 1
```

### GUI

GUI はブラウザを使わない通常の Windows デスクトップアプリです。開発実行には PySide6 が必要です。

```powershell
python -m venv .venv-gui
.\.venv-gui\Scripts\python.exe -m pip install -r requirements-gui.txt
$env:PYTHONPATH = "src"
.\.venv-gui\Scripts\python.exe -m stl_hole_tool.gui
```

GUI MVP でできること:

- 「開く」で ASCII/Binary STL を読み込み
- 3D ビューで回転、ズーム、パン
- モデル上をクリックして加工位置を指定
- 丸穴、マグネットポケット、六角ナットポケット、メートルねじ穴のプレビュー
- メートルねじ穴は「ねじ山あり」と「下穴のみ（安定）」を選択可能
- 「実行」で `engine.apply_hole` を呼び、加工後メッシュへ更新
- Undo
- 「名前を付けて保存」で Binary STL 保存

操作:

- 左ドラッグまたは右ドラッグ: 回転
- 中ドラッグまたは Shift + 左ドラッグ: パン。パン後は移動した視点中心を軸に回転します。
- ホイール: カーソル位置へズーム
- 左クリック: 加工位置を選択
- 回転はZ軸を上方向にしたオービットです。横ドラッグで正面から背面へ回れます。
- 縦ドラッグで上/下を越えて背面へ回れます。極点を越えたときは内部で折り返すので、画面は上下反転しません。
- ツールバーの「背面」で背面ビューへ直接切り替えできます。
- 3D 表示はスムーズシェーディングを使います。加工用メッシュや保存 STL の形状は変更しません。
- 穴あけ後のモデル表示は Z バッファ描画で安定化しています。回転中は軽量表示になり、手を離すと精細表示に戻ります。
- メートルねじ穴を選ぶと、クリアランスは標準で半径 `+0.1 mm` になります。ねじ穴直径としては `+0.2 mm` の余裕です。

### Windows EXE ビルド

PyInstaller で `dist\STLHoleTool\STLHoleTool.exe` を作ります。

```powershell
scripts\build_exe.ps1
```

または手動:

```powershell
python -m venv .venv-gui
.\.venv-gui\Scripts\python.exe -m pip install -r requirements-gui.txt
$env:PYTHONPATH = "src"
.\.venv-gui\Scripts\python.exe -m PyInstaller STLHoleTool.spec --noconfirm
```

作成後:

```powershell
dist\STLHoleTool\STLHoleTool.exe
```

この EXE はダブルクリック起動用です。Web アプリ化、ブラウザ起動、localhost サーバー起動、Docker は不要です。

## データファイル

ねじ、クリアランス穴、六角ナット、磁石、プリンタープロファイルは `src/stl_hole_tool/data/*.json` に分離しています。寸法表は用途、規格、サプライヤー、プリンタープロファイルで差し替えてください。

特に小径ナットやねじ寸法は、実部品や正式な規格表で必ず確認してください。MVP 付属値はプロトタイプ用の初期値です。

## 既知の制限

- MVP のブーリアンは、局所細分化した入力三角形を符号付き距離でクリップし、カッター境界面を追加する近似処理です。
- 複雑な非多様体 STL、自己交差、極端に粗い三角形では、watertight にならない場合があります。
- ねじ形状は 60 度プロファイルの印刷向け近似です。ISO/ASME の公差を保証するモデルではありません。
- GUI の 3D 表示は MVP 用の PySide6 ソフトウェア表示です。大規模 STL では表示を間引きます。
- 強度や安全性が必要な部品では、実物テストと正式寸法表の確認が必須です。

## テスト

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests
```

または pytest がない環境では:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests
```

GUI 手動テスト手順:

1. `samples\cube_20mm.stl` を開く
2. モデルが 3D ビューに表示されることを確認
3. 上面をクリックし、クリック位置 XYZ が表示されることを確認
4. 穴タイプを `丸穴`、直径 `4mm`、深さ `8mm` に設定
5. `プレビュー` で半透明の円柱が表示されることを確認
6. `実行` で穴加工が行われ、ビューが更新されることを確認
7. `Undo` で元に戻ることを確認
8. 再度加工し、`名前を付けて保存` で STL 保存できることを確認
9. 起動から保存まで、ブラウザが一切開かないことを確認
