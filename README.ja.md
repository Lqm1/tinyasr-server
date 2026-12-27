# TinyASR Server

[English](README.md) · [コンテナイメージ](https://github.com/Lqm1/tinyasr-server/pkgs/container/tinyasr-server) · [リリース](https://github.com/Lqm1/tinyasr-server/releases)

[Telegram の TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) を、OpenAI 互換の音声文字起こし API としてセルフホストできます。[公式の Rust 推論実装](https://github.com/dkaraush/tinyasr/tree/39021c5372df3d311c9968583c60331e03ab097b) を Axum から呼び出します。モデルと音声処理用の FFmpeg を同梱しており、イメージ取得後はオフラインで動作します。GPU は不要です。

## Docker で起動する

```sh
docker run --rm -p 127.0.0.1:8080:8080 ghcr.io/lqm1/tinyasr-server:latest
```

Linux AMD64 と ARM64 に対応しています。バージョンを固定する場合は [リリース一覧](https://github.com/Lqm1/tinyasr-server/releases) の番号を使います。

| タグ | 対応言語 |
| --- | --- |
| `latest` または `X.Y.Z` | 日本語、英語、ロシア語、ウクライナ語 |
| `full` または `X.Y.Z-full` | 公式の全38パック。75言語と各種表記に対応 |

別のターミナルで日本語の録音ファイルを送ります。

```sh
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F model=tinyasr -F file=@speech.wav -F language=ja
```

`language` を省略すると、TinyLID がインストール済みの言語から録音全体の言語を1つ選びます。短い音声や、言語が分かっている場合は明示的に指定してください。

> [!IMPORTANT]
> 上の例では認証を無効にしてローカルホストに限定しています。外部に公開する場合は `API_KEY` を設定し、TLS 対応のリバースプロキシを使ってください。`/v1` 以下のリクエストには `Authorization: Bearer <設定したキー>` を付けます。以下の SDK 例の `local` は認証無効時の仮の値です。認証を有効にした場合は自分のサーバー専用のキーに置き換えます。

## OpenAI Python SDK

`openai` をインストールし、接続先にローカルサーバーの `/v1` を指定します。

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
result = client.audio.transcriptions.create(
    model="tinyasr",
    file=Path("speech.wav"),
    response_format="verbose_json",
    timestamp_granularities=["word", "segment"],
)
print(result.text)
```

## Vercel AI SDK

`ai` と `@ai-sdk/openai` をインストールして、Node.js で実行します。

```js
import { readFile } from 'node:fs/promises';
import { createOpenAI } from '@ai-sdk/openai';
import { transcribe } from 'ai';

const local = createOpenAI({
  baseURL: 'http://127.0.0.1:8080/v1',
  apiKey: 'local',
});

const result = await transcribe({
  model: local.transcription('tinyasr'),
  audio: await readFile('speech.wav'),
  providerOptions: { openai: { responseFormat: 'verbose_json' } },
});
console.log(result.text, result.segments);
```

## API の対応範囲

[OpenAPI 3.1 定義ファイル](openapi.yaml) からクライアントを生成したり、API テストツールにエンドポイントを取り込んだりできます。

- `GET /health` は認証不要です。起動完了後に `{"status":"ok"}` を返します。
- `GET /v1/models` と `GET /v1/models/{id}` でモデルを確認できます。`tinyasr` と互換用の別名 `whisper-1` はいずれも TinyASR を実行します。
- `POST /v1/audio/transcriptions` に `multipart/form-data` で `file` 1件と `model` を送ります。WAV、MP3、FLAC、M4A/MP4、Ogg、WebM、AAC、AIFF などに対応します。最初の音声ストリームを FFmpeg で 16 kHz モノラルに変換します。
- `response_format` は `json`（既定）、`text`、`verbose_json`、`srt`、`vtt` に対応します。`verbose_json` では `timestamp_granularities[]` に `word` と `segment`（既定）を個別に、または両方指定できます。時刻の単位は秒です。単語の境界はモデルに従うため、日本語では一文全体が1単位になることがあります。
- `language` には `ja`、`ja-Hira`、`ja-Kana`、`zh-Hant` など、導入済みのモデルに対応する言語・表記を指定します。`languages[]` に1件だけ指定することもできます。自動判定で発話がなければ、本文は空、言語は `und` です。
- `prompt` から抽出した語彙、または `keywords[]` で列挙した語句を認識候補に反映します。ほかに `temperature=0`、`stream=false`、`chunking_strategy=auto` を受け付けます。

ストリーミング応答、翻訳、話者分離、対数確率の計算には対応していません。Whisper のレスポンス形式を要求するクライアント向けに、各区間の `tokens` は空配列、`temperature`、`avg_logprob`、`compression_ratio`、`no_speech_prob` は固定値の 0 を返します。信頼度の評価には使えません。

エラーは OpenAI 形式の `error` オブジェクトです。入力不正は 400、認証失敗は 401、未知のモデルは 404、アップロードのタイムアウトは 408、容量・再生時間超過は 413、同時処理数超過は `Retry-After` 付きの 429 を返します。

## 環境変数

Docker の `-e` または `--env-file` で設定します。次の例では、シェルに設定済みの `API_KEY` をコンテナに渡し、既定の言語を日本語にします。

```sh
docker run --rm -p 127.0.0.1:8080:8080 -e API_KEY -e TINYASR_LANGUAGE=ja \
  ghcr.io/lqm1/tinyasr-server:latest
```

| 環境変数 | Docker での既定値 | 役割 |
| --- | --- | --- |
| `BIND_ADDR` | `0.0.0.0:8080` | コンテナ内の待ち受けアドレス |
| `API_KEY` | 未設定 | Bearer 認証用のキー。空文字を明示すると起動時にエラー |
| `MAX_UPLOAD_MB` | `25` | ファイル容量の上限（MiB）。アップロードの制限時間は120秒 |
| `MAX_AUDIO_SECONDS` | `1800` | 変換後の音声の長さの上限（秒） |
| `MAX_CONCURRENT_REQUESTS` | `2` | アップロードと推論を合わせた同時処理数 |
| `TINYASR_MODEL_DIR` | `/models` | 展開済みの公式モデルを置くディレクトリ |
| `TINYASR_LANGUAGE` | `auto` | 既定の言語。リクエストの言語指定が優先 |
| `TINYASR_THREADS` | 利用可能な CPU 数、最大4 | 呼び出し元を含むモデルごとのスレッド数 |
| `TINYASR_BEAM` | `4` | ビーム幅（1～64）。1 は貪欲法 |
| `TINYASR_PARAGRAPHS` | `true` | TinyPar による長文の段落分け |
| `TINYASR_CONTEXT_SCORE` | `1.3` | 語彙ヒントの重み（正の数） |
| `TINYASR_HOTWORDS` | 未設定 | `prompt` と `keywords[]` を省略した際に使う、カンマ区切りの語句 |
| `TINYASR_CACHE_SIZE` | `2` | メモリに残す直近の ASR パック数 |

アップロードには無名の一時ファイルを使います。ルートファイルシステムを読み取り専用にする場合は `--read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m` を追加し、ファイル容量上限と同時処理数の積に応じて一時領域を確保してください。データベースや永続ストレージは不要です。

## ビルドとリリース

```sh
docker build -t tinyasr-server .
docker build --target full -t tinyasr-server:full .
```

ネイティブ開発には Rust 2024 Edition 対応の安定版と、`fd` プロトコル対応の FFmpeg を使います。`cargo fmt --check`、`cargo clippy --locked --all-targets -- -D warnings`、`cargo test --locked` で検証できます。初回の Cargo 実行では公式リポジトリの履歴とモデルを取得するため、数 GB の空き容量が必要です。

[対応するモデル](https://github.com/dkaraush/tinyasr/tree/39021c5372df3d311c9968583c60331e03ab097b/models) を `models/` に展開し、`cargo run --release --locked` で起動します。少なくとも1つの `.tzf` と `silero_vad.onnx`、自動判定には `tinylid.bin`、段落分けには `tinypar.tpar` が必要です。ネイティブ版の既定の待ち受け先は `127.0.0.1:8080` です。

[GitHub Actions](.github/workflows/ci.yml) で Rust の検査を行い、AMD64 と ARM64 の各ランナーでイメージをビルドして OpenAI Python、OpenAI Node、Vercel AI SDK からテストします。`master` では [git-cliff](cliff.toml) が Conventional Commits をもとにバージョンを決定します。破壊的変更はメジャー、`feat` はマイナー、`fix`・`perf`・`revert` はパッチを更新します。それ以外の変更だけではリリースしません。両イメージの公開後に GitHub のリリースとタグを作成します。認証には GitHub が発行するワークフロー用トークンを使います。

[サーバー](LICENSE) と [公式の実装・モデル](https://github.com/dkaraush/tinyasr/tree/39021c5372df3d311c9968583c60331e03ab097b) には GPL-3.0-or-later が適用されます。[FFmpeg](https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz) は LGPL-2.1-or-later の構成でビルドします。ソースとビルド条件は [Dockerfile](Dockerfile) に記載しています。
