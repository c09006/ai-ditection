# Object Finder Web App

高密度な画像の中から、ユーザーが入力した任意の物体を探す最小構成の Web アプリです。  
GroundingDINO ベースの zero-shot 検出を FastAPI バックエンドで実行し、フロントエンドは 1 ページの HTML + JavaScript で構成しています。

## 既存構成の要約

このタスク着手時点で、リポジトリはほぼ空の状態でした。  
現在は要件に合わせて `backend/`, `frontend/`, `README.md`, `requirements.txt`, `.env.example` を新規追加しています。

## 実装方針

- バックエンドは `FastAPI`
- フロントエンドは素の `HTML + JavaScript`
- 物体検出は Hugging Face `transformers` 経由の `GroundingDINO`
- クエリ正規化は辞書ベースで、今後拡張しやすい構成
- 高密度画像向けに `1x1`, `2x2`, `3x3` のタイル推論に対応
- 重複 bbox は IoU ベースで統合
- 将来的に SAM を追加しやすいように責務を分離

## ディレクトリ構成

```text
backend/
  main.py
  config.py
  schemas.py
  services/
    detector.py
    box_ops.py
    tiling.py
    visualization.py
    query_dictionary.py
    query_normalizer.py
frontend/
  index.html
  app.js
requirements.txt
.env.example
README.md
```

## セットアップ

Anaconda / Miniconda の仮想環境を使う例です。

```powershell
conda create -n object-finder python=3.12 -y
conda activate object-finder
pip install -r requirements.txt
Copy-Item .env.example .env
```

環境名 `object-finder` は任意の名前に変更できます。

`conda activate` が使えない場合は、先に Anaconda Prompt か Miniconda Prompt を開いてから実行してください。

## 起動方法

```powershell
conda activate object-finder
uvicorn backend.main:app --reload
```

ブラウザで次を開きます。

- [http://127.0.0.1:8000](http://127.0.0.1:8000)

## 使い方

1. 画像をアップロードします。
2. `dice`, `red ball`, `toy car`, `yellow cube` などの検索語を入力します。
3. `1x1`, `2x2`, `3x3` のいずれかのタイル分割を選びます。
4. `Detect` ボタンを押します。
5. 結果画像と候補一覧を確認します。

日本語入力にも対応しており、正規化辞書は [backend/services/query_dictionary.py](C:/Users/cglab01/Documents/Codex/2026-04-23-web-dice-red-ball-toy-car/backend/services/query_dictionary.py) で管理しています。

## API

### `GET /api/health`

ヘルスチェック用です。設定されているモデル ID も返します。

### `POST /api/detect`

`multipart/form-data` で次を受け付けます。

- `image`: アップロード画像
- `query`: 検索語
- `tile_grid`: `1`, `2`, `3`

返却内容:

- 正規化前後のクエリ情報
- 画像サイズ
- 上位候補の `bbox`, `label`, `score`
- bbox 描画済みの結果画像（base64 PNG）

## 検出ロジック

`[backend/services/detector.py](C:/Users/cglab01/Documents/Codex/2026-04-23-web-dice-red-ball-toy-car/backend/services/detector.py)` では `AutoProcessor`, `AutoModelForZeroShotObjectDetection`, `post_process_grounded_object_detection` を使って検出しています。  
Grounding DINO の基本的な使い方は Hugging Face の公式ドキュメントに沿っています。

参考:

- [Grounding DINO docs (Hugging Face)](https://huggingface.co/docs/transformers/main/en/model_doc/grounding-dino)

## 設定値

`.env` で次の値を調整できます。

- `GROUNDING_DINO_MODEL_ID`
- `BOX_THRESHOLD`
- `TEXT_THRESHOLD`
- `DEFAULT_TILE_GRID`
- `MAX_RESULTS`
- `MERGE_IOU_THRESHOLD`
- `MAX_UPLOAD_MB`
- `MODEL_DEVICE`

## 確認ポイント

- 画像アップロードができる
- 英語と日本語の検索語を受け付ける
- 結果画像が返る
- bbox が描画される
- 候補一覧がテキストで表示される
- タイル分割の切り替えができる

## 現状の制約

- 初回実行時はモデルのダウンロードに時間がかかることがあります
- CPU 実行では高密度画像の推論に時間がかかることがあります
- 検出精度は検索語や閾値設定の影響を受けます

## 補足

- `torch` の導入に時間がかかることがあります
- GPU を使いたい場合は、利用する CUDA 環境に合わせて `torch` のインストール方法を調整してください
- まずは CPU 環境で動作確認し、その後 GPU 対応に切り替える進め方がおすすめです

## 今後の拡張案

- SAM を追加して bbox からマスク表示へ拡張
- 複数クエリの同時入力
- 辞書に加えて翻訳や同義語展開を追加
- bbox 統合ロジックの高度化
