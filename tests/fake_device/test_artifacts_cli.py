"""The artifact index CLI (vllm_axelera.artifacts_cli): list and pull builds from an index,
over HTTP and from a local path, as a release's CLI would. The index is written here the way
publishing writes it (an entry per build from describe_build); publishing itself is internal."""

from __future__ import annotations

import functools
import hashlib
import http.client
import http.server
import json
import threading
from pathlib import Path

import pytest

from vllm_axelera import artifacts_cli as cli


def _build(root: Path, name: str, *, buckets=None, chunks=None, extra=b"graph") -> Path:
    d = root / name
    (d / "sub").mkdir(parents=True)
    manifest = {
        "repo_id": "Qwen/Qwen3-0.6B",
        "context_len": 2048,
        "decode_batch_size": 8,
        "batch_size": 8,
        "prefill_batch_size": 1,
        "chunk_len": 1024,
        "stages": [{"ignored": True}],
    }
    if buckets:
        manifest |= {"context_buckets": buckets, "prefill_context_buckets": buckets}
    if chunks:
        manifest["bucket_chunk_lens"] = chunks
    (d / "pipeline.json").write_text(json.dumps(manifest))
    (d / "model.json").write_bytes(extra)
    (d / "license.txt").write_text("Apache License 2.0 (test)\n")
    (d / "sub" / "w.bin").write_bytes(b"\0" * 3000)
    # Build-side outputs: never indexed.
    (d / "build.log").write_text("log")
    (d / "quantized_model").mkdir()
    (d / "quantized_model" / "tensors.safetensors").write_bytes(b"q")
    return d


def _index(index: Path, build: Path, meta: dict | None = None) -> None:
    """Add or overwrite `build`'s entry in `index`, as publishing does."""
    data = json.loads(index.read_text()) if index.exists() else {"schema": 1, "artifacts": {}}
    data["artifacts"][build.name] = (meta or {}) | cli.describe_build(build)
    data["artifacts"] = dict(sorted(data["artifacts"].items()))
    index.write_text(json.dumps(data, indent=1))


@pytest.fixture
def published(tmp_path):
    """A bucket-like directory: two builds and an index.json describing them."""
    store = tmp_path / "store"
    _build(store, "plain-2048-dbs8-pbs1")
    _build(
        store,
        "plain-2048-dbs8-pbs1-buckets",
        buckets=[128, 512, 2048],
        chunks=[64, 256, 1024],
    )
    index = store / "index.json"
    for build in sorted(store.glob("plain-*")):
        _index(index, build, {"perf": {"output_tok_s": 100.0}})
    return store, index


def _poison(index: Path, name: str, rel: str, content: bytes, store: Path) -> None:
    """Add file `rel` to build `name` in the index, with matching content in the store."""
    data = json.loads(index.read_text())
    data["artifacts"][name]["files"][rel] = {
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
    }
    index.write_text(json.dumps(data))


@pytest.fixture
def http_index(published):
    store, _ = published
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(store))
    handler.log_message = lambda *a, **k: None  # type: ignore[attr-defined]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/index.json", store
    server.shutdown()


def test_index_records_shape_chunks_and_files_but_not_build_outputs(published):
    _, index = published
    entries = json.loads(index.read_text())["artifacts"]
    entry = entries["plain-2048-dbs8-pbs1-buckets"]
    assert entry["context_buckets"] == [128, 512, 2048]
    assert entry["bucket_chunk_lens"] == [64, 256, 1024]
    assert entry["chunk_len"] == 1024
    assert entry["perf"] == {"output_tok_s": 100.0}
    assert "stages" not in entry
    assert set(entry["files"]) == {"pipeline.json", "model.json", "license.txt", "sub/w.bin"}
    assert entry["files"]["model.json"]["sha256"] == hashlib.sha256(b"graph").hexdigest()


def test_list_shows_buckets_and_per_bucket_chunks(published, capsys):
    _, index = published
    assert cli.main(["list", "--index", str(index), "--root", "/nonexistent"]) == 0
    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if "-buckets" in line)
    assert "128,512,2048" in row and "64,256,1024" in row
    plain = next(line for line in out.splitlines() if line.startswith("plain-2048-dbs8-pbs1 "))
    assert " 1024 " in plain


def test_list_shows_perf_when_published_with_it(published, capsys):
    _, index = published
    data = json.loads(index.read_text())
    data["artifacts"]["plain-2048-dbs8-pbs1"]["perf"] = {
        "output_tok_s": 103.4,
        "ttft_s": 3.19,
        "tpot_ms": 65.2,
    }
    data["artifacts"]["plain-2048-dbs8-pbs1-buckets"].pop("perf")
    index.write_text(json.dumps(data))
    assert cli.main(["list", "--index", str(index), "--root", "/nonexistent"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[6:9] == ["TOK/S", "TTFT", "TPOT"]
    plain = next(line for line in lines if line.startswith("plain-2048-dbs8-pbs1 "))
    assert "103.4" in plain and "3.19 s" in plain and "65.2 ms" in plain
    bucketed = next(line for line in lines if "-buckets" in line)
    assert bucketed.split()[6:9] == ["-", "-", "-"]


def test_pull_over_http_verifies_and_is_incremental(http_index, tmp_path, monkeypatch):
    url, _ = http_index
    root = tmp_path / "artifacts"
    name = "plain-2048-dbs8-pbs1"
    assert cli.main(["pull", name, "--index", url, "--root", str(root)]) == 0
    dest = root / name
    assert (dest / "model.json").read_bytes() == b"graph"
    assert (dest / "sub" / "w.bin").stat().st_size == 3000
    assert not (dest / "build.log").exists() and not (dest / "quantized_model").exists()

    fetched = []
    real = cli._download
    monkeypatch.setattr(cli, "_download", lambda loc, *a: (fetched.append(loc), real(loc, *a)))
    assert cli.main(["pull", name, "--index", url, "--root", str(root)]) == 0
    assert fetched == []  # nothing changed, nothing fetched

    (dest / "model.json").write_bytes(b"graff")  # same size, different bytes, stamp says ok
    (dest / "sub" / "w.bin").write_bytes(b"short")  # size differs: refetched
    assert cli.main(["pull", name, "--index", url, "--root", str(root)]) == 0
    # Only w.bin: model.json's stamp still matches, and the unchanged pipeline.json is kept.
    assert [f.rsplit("/", 2)[-2:] for f in fetched] == [["sub", "w.bin"]]


def test_republished_build_replaces_stale_files(published, tmp_path):
    store, index = published
    root = tmp_path / "artifacts"
    name = "plain-2048-dbs8-pbs1"
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    (store / name / "sub" / "w.bin").unlink()
    (store / name / "model.json").write_bytes(b"graph v2")
    (root / name / "mine.txt").write_text("not from the index")
    _index(index, store / name)
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    assert (root / name / "model.json").read_bytes() == b"graph v2"
    assert not (root / name / "sub" / "w.bin").exists()
    assert (root / name / "mine.txt").exists()


def test_corrupt_file_is_refused_and_leaves_no_build(published, tmp_path, monkeypatch):
    store, index = published
    monkeypatch.setattr(cli, "RETRIES", 1)
    name = "plain-2048-dbs8-pbs1"
    (store / name / "sub" / "w.bin").write_bytes(b"\1" * 3000)  # same size, wrong sha256
    root = tmp_path / "artifacts"
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 1
    assert not (root / name / "sub" / "w.bin").exists()
    assert not (root / name / "pipeline.json").exists()  # never looks servable


def test_unknown_name_and_newer_schema_fail_cleanly(published, capsys):
    _, index = published
    assert cli.main(["pull", "nope", "--index", str(index)]) == 1
    assert "no build named 'nope'" in capsys.readouterr().err
    data = json.loads(index.read_text()) | {"schema": cli.SCHEMA + 1}
    index.write_text(json.dumps(data))
    assert cli.main(["list", "--index", str(index)]) == 1
    assert "Update vllm-axelera" in capsys.readouterr().err


@pytest.mark.parametrize(
    "rel",
    [
        "../../OUTSIDE.txt",
        "/tmp/abs.txt",
        "sub/../../x",
        "a\\b",
        "./x",
        "a//b",
        ".axelera-artifact.json",
    ],
)
def test_index_paths_that_escape_the_build_are_refused(published, tmp_path, rel, capsys):
    store, index = published
    _poison(index, "plain-2048-dbs8-pbs1", rel, b"evil", store)
    root = tmp_path / "root" / "sub"
    assert (
        cli.main(["pull", "plain-2048-dbs8-pbs1", "--index", str(index), "--root", str(root)]) == 1
    )
    assert "is not a valid file path" in capsys.readouterr().err
    assert not (tmp_path / "root" / "OUTSIDE.txt").exists()
    assert not root.exists()  # refused while reading the index, before touching the disk


@pytest.mark.parametrize("name", ["..", "../up", "a/b", ""])
def test_index_build_names_that_escape_the_root_are_refused(published, name, capsys):
    _, index = published
    data = json.loads(index.read_text())
    data["artifacts"][name] = data["artifacts"]["plain-2048-dbs8-pbs1"]
    index.write_text(json.dumps(data))
    assert cli.main(["list", "--index", str(index)]) == 1
    assert "is not a valid build name" in capsys.readouterr().err


def test_a_tampered_stamp_cannot_delete_outside_the_build(published, tmp_path):
    _, index = published
    root = tmp_path / "artifacts"
    name = "plain-2048-dbs8-pbs1"
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    stamp = root / name / cli.STAMP
    data = json.loads(stamp.read_text())
    data["files"]["../../victim.txt"] = "0" * 64
    stamp.write_text(json.dumps(data))
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    assert victim.read_text() == "keep me"


def test_a_symlink_inside_the_build_cannot_redirect_a_write(published, tmp_path):
    store, index = published
    root = tmp_path / "artifacts"
    name = "plain-2048-dbs8-pbs1"
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / name).mkdir(parents=True)
    (root / name / "sub").symlink_to(outside)  # sub/w.bin is in the index
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 1
    assert list(outside.iterdir()) == []


def test_a_failed_update_leaves_the_build_in_place(published, tmp_path, monkeypatch):
    """A pull that gets a stale CDN copy of a republished file keeps the working build."""
    store, index = published
    monkeypatch.setattr(cli, "RETRIES", 1)
    root = tmp_path / "artifacts"
    name = "plain-2048-dbs8-pbs1"
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    # Republish with a new model.json but the same pipeline.json, then break the download.
    (store / name / "model.json").write_bytes(b"graph v2")
    _index(index, store / name)
    (store / name / "model.json").write_bytes(b"graph v3")  # no longer matches the index
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 1
    assert (root / name / "pipeline.json").exists()
    assert (root / name / "model.json").read_bytes() == b"graph"  # the old build, whole
    (store / name / "model.json").write_bytes(b"graph v2")
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    assert (root / name / "pipeline.json").exists()
    assert (root / name / "model.json").read_bytes() == b"graph v2"


def test_a_missing_file_fails_without_retrying(published, tmp_path, monkeypatch):
    store, index = published
    name = "plain-2048-dbs8-pbs1"
    (store / name / "model.json").unlink()
    monkeypatch.setattr(cli.time, "sleep", lambda s: pytest.fail("retried a missing file"))
    root = tmp_path / "artifacts"
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 1


def test_a_dropped_connection_is_retried(published, tmp_path, monkeypatch):
    _, index = published
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    real_open = cli._open
    calls = {"n": 0}

    def flaky(loc):
        if loc.endswith("model.json") and calls["n"] == 0:
            calls["n"] += 1
            raise http.client.IncompleteRead(b"")
        return real_open(loc)

    monkeypatch.setattr(cli, "_open", flaky)
    root = tmp_path / "artifacts"
    name = "plain-2048-dbs8-pbs1"
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    assert (root / name / "model.json").read_bytes() == b"graph"


def test_malformed_indexes_are_errors_not_tracebacks(published, capsys):
    _, index = published
    good = json.loads(index.read_text())
    for bad in (
        good | {"schema": "1"},
        {"schema": 1, "artifacts": {"x": {"files": {}}}},
        {"schema": 1, "artifacts": {"x": {"files": {"a": {"sha256": "nothex", "size": 1}}}}},
        {"schema": 1, "artifacts": {"x": []}},
    ):
        index.write_text(json.dumps(bad))
        assert cli.main(["list", "--index", str(index)]) == 1
    index.write_bytes(b"\xff\xfe")
    assert cli.main(["list", "--index", str(index)]) == 1


def test_a_listed_build_with_files_missing_is_not_pulled(published, tmp_path, capsys):
    _, index = published
    root = tmp_path / "artifacts"
    name = "plain-2048-dbs8-pbs1"
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    (root / name / "sub" / "w.bin").unlink()
    capsys.readouterr()
    assert cli.main(["list", "--index", str(index), "--root", str(root)]) == 0
    row = next(r for r in capsys.readouterr().out.splitlines() if r.startswith(name + " "))
    assert row.split()[-1] == "outdated"


def test_jobs_must_be_positive(published):
    _, index = published
    with pytest.raises(SystemExit):
        cli.main(["pull", "plain-2048-dbs8-pbs1", "--index", str(index), "--jobs", "0"])


def test_an_interrupted_pull_keeps_what_it_verified(published, tmp_path, monkeypatch):
    """Ctrl-C partway: the files already verified are stamped, so the rerun skips them."""
    store, index = published
    root = tmp_path / "artifacts"
    name = "plain-2048-dbs8-pbs1"
    real = cli._download
    fetched = []

    def interrupt_on_weights(loc, *a):
        if loc.endswith("w.bin"):
            raise KeyboardInterrupt
        fetched.append(loc)
        return real(loc, *a)

    monkeypatch.setattr(cli, "_download", interrupt_on_weights)
    assert (
        cli.main(["pull", name, "--index", str(index), "--root", str(root), "--jobs", "1"]) == 130
    )
    assert not (root / name / "pipeline.json").exists()
    done = [loc.rsplit("/", 1)[-1] for loc in fetched]
    assert done  # something finished before the interrupt

    fetched.clear()
    monkeypatch.setattr(cli, "_download", lambda loc, *a: (fetched.append(loc), real(loc, *a)))
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    again = [loc.rsplit("/", 1)[-1] for loc in fetched]
    assert not set(again) & set(done)
    assert "w.bin" in again and (root / name / "pipeline.json").exists()


def test_pull_names_the_build_it_wrote(published, tmp_path, capsys):
    _, index = published
    root = tmp_path / "elsewhere"
    assert (
        cli.main(["pull", "plain-2048-dbs8-pbs1", "--index", str(index), "--root", str(root)]) == 0
    )
    assert f"ARTIFACT={root / 'plain-2048-dbs8-pbs1'} scripts/serve.sh" in capsys.readouterr().err


def test_an_update_that_only_drops_files(published, tmp_path, capsys):
    store, index = published
    root = tmp_path / "artifacts"
    name = "plain-2048-dbs8-pbs1"
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    (store / name / "sub" / "w.bin").unlink()
    _index(index, store / name)
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    assert not (root / name / "sub" / "w.bin").exists()
    assert (root / name / "pipeline.json").exists()
    assert not (root / name / cli.STAGING).exists()
    # The unchanged pipeline.json was moved aside and back: it is stamped by its sha256, so the
    # build is current and the next pull fetches nothing.
    stamp = json.loads((root / name / cli.STAMP).read_text())
    want = json.loads(index.read_text())["artifacts"][name]["files"]
    assert stamp["files"] == {rel: f["sha256"] for rel, f in want.items()}
    assert cli.main(["pull", name, "--index", str(index), "--root", str(root)]) == 0
    assert f": 0 of {len(want)} file(s)" in capsys.readouterr().err


def test_a_build_without_a_license(tmp_path, capsys):
    build = _build(tmp_path, "nolicense-2048-dbs8-pbs1")
    (build / "license.txt").unlink()
    index = tmp_path / "index.json"
    _index(index, build)
    args = ["nolicense-2048-dbs8-pbs1", "--index", str(index), "--root", str(tmp_path / "a")]
    assert cli.main(["info", *args]) == 0
    assert json.loads(capsys.readouterr().out)["license"] == "-"
    assert cli.main(["license", *args]) == 1
    assert "comes with no license.txt" in capsys.readouterr().err


def test_license_is_shown_without_pulling_and_from_the_pulled_copy(
    http_index, tmp_path, monkeypatch, capsys
):
    url, _ = http_index
    root = tmp_path / "artifacts"
    name = "plain-2048-dbs8-pbs1"
    args = ["--index", url, "--root", str(root)]
    assert cli.main(["license", name, *args]) == 0
    assert capsys.readouterr().out == "Apache License 2.0 (test)\n"
    assert not (root / name).exists()  # fetched the one file, pulled nothing

    assert cli.main(["pull", name, *args]) == 0
    assert "license.txt" in capsys.readouterr().err
    real = cli._read

    def no_license_fetch(loc):
        assert not loc.endswith("license.txt"), "fetched the license again"
        return real(loc)

    monkeypatch.setattr(cli, "_read", no_license_fetch)
    assert cli.main(["license", name, *args]) == 0
    assert capsys.readouterr().out == "Apache License 2.0 (test)\n"
    assert cli.main(["info", name, *args]) == 0
    assert (
        json.loads(capsys.readouterr().out)["license"] == f"vllm-axelera-artifacts license {name}"
    )


def test_license_refuses_a_copy_that_does_not_match_the_index(published, tmp_path, capsys):
    store, index = published
    name = "plain-2048-dbs8-pbs1"
    (store / name / "license.txt").write_text("something else\n")
    assert cli.main(["license", name, "--index", str(index), "--root", str(tmp_path)]) == 1
    assert capsys.readouterr().out == ""


class _Bar:
    made: list[_Bar] = []

    def __init__(self, total: int, desc: str):
        self.total, self.desc, self.n, self.closed = total, desc, 0, False
        _Bar.made.append(self)

    def update(self, n: int) -> None:
        self.n += n

    def set_postfix_str(self, s: str) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_pull_reports_progress_in_bytes(http_index, tmp_path, monkeypatch):
    url, _ = http_index
    _Bar.made = []
    monkeypatch.setattr(cli, "ProgressBar", _Bar)
    name = "plain-2048-dbs8-pbs1"
    assert cli.main(["pull", name, "--index", url, "--root", str(tmp_path / "a")]) == 0
    [bar] = _Bar.made
    assert bar.desc == name and bar.closed
    assert bar.n == bar.total > 0


def test_a_failed_download_gives_back_what_it_counted(tmp_path, monkeypatch):
    src = tmp_path / "f"
    src.write_bytes(b"x" * 10)
    counted = []
    monkeypatch.setattr(cli, "RETRIES", 1)
    with pytest.raises(cli.CliError):
        cli._download(str(src), tmp_path / "out", "0" * 64, 10, counted.append)
    assert sum(counted) == 0 and 10 in counted


def test_no_progress_bar_off_a_terminal(capsys):
    bar = cli.ProgressBar(100, "x")
    bar.update(50)
    bar.close()
    assert isinstance(bar._bar, cli._NoBar)
    assert capsys.readouterr().err == ""
