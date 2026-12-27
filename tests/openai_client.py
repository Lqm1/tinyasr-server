"""Exercise a running server with the public JFK speech sample."""

import os
import sys
from pathlib import Path

from openai import AuthenticationError, BadRequestError, OpenAI

client = OpenAI(
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    max_retries=0,
)
audio = Path(sys.argv[1])
assert client.models.retrieve("tinyasr").id == "tinyasr"
assert "whisper-1" in {model.id for model in client.models.list()}

try:
    client.with_options(api_key="incorrect").models.list()
except AuthenticationError as error:
    assert error.code == "invalid_api_key"
else:
    raise AssertionError("Invalid key accepted")

transcribe = client.audio.transcriptions.create
result = transcribe(
    model="tinyasr",
    file=audio,
    response_format="verbose_json",
    timestamp_granularities=["word", "segment"],
)
assert result.language == "en"
assert 10 < result.duration < 12
assert "your country" in result.text.lower()
assert result.segments and result.words
for item in [*result.words, *result.segments]:
    assert 0 <= item.start <= item.end <= result.duration

for fmt, marker in [("text", "country"), ("srt", " --> "), ("vtt", "WEBVTT")]:
    output = transcribe(model="whisper-1", file=audio, language="en", response_format=fmt)
    assert marker.lower() in output.lower()

try:
    transcribe(model="tinyasr", file=("invalid.wav", b"invalid"))
except BadRequestError as error:
    assert error.param == "file"
else:
    raise AssertionError("Invalid audio accepted")
