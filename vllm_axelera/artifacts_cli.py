"""List and download prebuilt Europa artifacts from an artifact index.

    vllm-axelera-artifacts list                       # the builds in the index
    vllm-axelera-artifacts info qwen3-8b-2048-dbs8-pbs1
    vllm-axelera-artifacts pull qwen3-8b-2048-dbs8-pbs1
    vllm-axelera-artifacts license qwen3-8b-2048-dbs8-pbs1  # the terms the build is under

Installed with the package as `vllm-axelera-artifacts`; from an uninstalled checkout, run
`python -m vllm_axelera.artifacts_cli`. It does not import vLLM, and needs the aws CLI only
for s3:// locations.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

# Where the artifact catalog lives: public, so reading it needs no credentials. --index or
# AXELERA_ARTIFACT_INDEX points elsewhere.
DEFAULT_INDEX = "https://media.axelera.ai/artifacts/vllm/models/index.json"
INDEX_ENV = "AXELERA_ARTIFACT_INDEX"
# Same root the plugin reads (vllm_axelera.artifact); not imported, so no vLLM is needed.
ROOT_ENV = "AXELERA_ARTIFACT_ROOT"
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "artifacts"

SCHEMA = 1
# Build-side outputs the server never reads: never indexed, never pulled.
EXCLUDED_DIRS = ("quantized_model",)
EXCLUDED_FILES = ("build.log",)
# Written into each pulled build: which index entry it came from and the sha256 of every file
# verified so far, so a rerun skips them without rehashing gigabytes.
STAMP = ".axelera-artifact.json"
# A build that comes with license terms carries them in this file (pulled like any other).
LICENSE_FILE = "license.txt"
# Inside a pulled build: where an update downloads its new files, so the build in place stays
# whole until every one of them is verified.
STAGING = ".axelera-staging"
# Shape keys copied from pipeline.json into the index entry.
SHAPE_KEYS = (
    "repo_id",
    "architecture",
    "generation",
    "num_cores",
    "context_len",
    "decode_batch_size",
    "prefill_batch_size",
    # Prefill runs in chunks of chunk_len tokens; a bucketed build may compile each prefill
    # bucket at its own chunk (bucket_chunk_lens, aligned with prefill_context_buckets), and
    # needs min_padded_remainder real tokens in every padded call.
    "chunk_len",
    "bucket_chunk_lens",
    "min_padded_remainder",
    "context_buckets",
    "prefill_context_buckets",
    "device_lm_head",
)
JOBS = 16
RETRIES = 3


class CliError(Exception):
    pass


class NotFound(CliError):
    """The location does not exist: retrying will not help."""


# --------------------------------------------------------------------------- validation
# The index comes from a server, or whatever --index names: every name and path in it is
# checked before it is joined onto a local directory, so an entry cannot write or delete
# outside the build's own directory.
def _check_name(name: object, loc: str) -> str:
    if not isinstance(name, str) or name in ("", ".", "..") or any(c in name for c in "/\\\0"):
        raise CliError(f"{loc}: {name!r} is not a valid build name")
    return name


def _check_rel(rel: object, where: str) -> str:
    """`rel` if it is a plain relative POSIX path inside a build directory, else CliError."""
    if not isinstance(rel, str) or not rel or "\\" in rel or "\0" in rel or rel.startswith("/"):
        raise CliError(f"{where}: {rel!r} is not a valid file path")
    parts = rel.split("/")
    if (
        any(part in ("", ".", "..") for part in parts)
        or rel == STAMP
        or parts[0] == STAGING
        or rel.endswith(".part")
    ):
        raise CliError(f"{where}: {rel!r} is not a valid file path")
    return rel


def _inside(dest: Path, rel: str) -> Path:
    """`dest / rel`, refusing anything that resolves outside `dest` (e.g. through a symlink)."""
    target = dest / rel
    if not target.resolve().is_relative_to(dest.resolve()):
        raise CliError(f"{rel!r} resolves outside {dest}")
    return target


def _check_index(index: object, loc: str) -> dict:
    if not isinstance(index, dict) or not isinstance(index.get("artifacts"), dict):
        raise CliError(f"{loc} is not an artifact index (no 'artifacts' object)")
    schema = index.get("schema", SCHEMA)
    if not isinstance(schema, int):
        raise CliError(f"{loc}: 'schema' must be an integer, not {schema!r}")
    # Every build an index lists is assumed servable by this release. A newer schema is how a
    # later index would say otherwise (e.g. by versioning the artifact format), so refuse one.
    if schema > SCHEMA:
        raise CliError(
            f"{loc} uses index schema {schema}; this CLI reads up to {SCHEMA}. "
            "Update vllm-axelera."
        )
    for name, entry in index["artifacts"].items():
        _check_name(name, loc)
        files = entry.get("files") if isinstance(entry, dict) else None
        if not isinstance(files, dict) or not files:
            raise CliError(f"{loc}: build {name!r} lists no files")
        for rel, f in files.items():
            _check_rel(rel, f"{loc}: build {name!r}")
            sha, size = (f.get("sha256"), f.get("size")) if isinstance(f, dict) else (None, None)
            if not (
                isinstance(sha, str)
                and len(sha) == 64
                and all(c in "0123456789abcdef" for c in sha)
                and isinstance(size, int)
                and size >= 0
            ):
                raise CliError(f"{loc}: build {name!r}, file {rel!r}: bad sha256 or size")
    return index


# --------------------------------------------------------------------------- transport
def _is_url(loc: str) -> bool:
    return loc.startswith(("http://", "https://", "s3://", "file://"))


def _join(base: str, *parts: str) -> str:
    if _is_url(base):
        return "/".join([base.rstrip("/"), *parts])
    return str(Path(base, *parts))


def _parent(loc: str) -> str:
    if _is_url(loc):
        return loc.rsplit("/", 1)[0]
    return str(Path(loc).parent)


def _open(loc: str):
    """A readable binary stream for `loc`, and a callable that closes it and raises on failure."""
    if loc.startswith("s3://"):
        if shutil.which("aws") is None:
            raise CliError(f"{loc} needs the aws CLI, which is not installed")
        proc = subprocess.Popen(
            ["aws", "s3", "cp", "--only-show-errors", loc, "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout, stderr = proc.stdout, proc.stderr
        assert stdout is not None and stderr is not None

        def done() -> None:
            stdout.close()
            err = stderr.read().decode().strip()
            if proc.wait() != 0:
                if "(404)" in err or "Not Found" in err:
                    raise NotFound(f"could not read {loc}: not found")
                raise CliError(f"could not read {loc}: {err or 'aws s3 cp failed'}")

        return stdout, done
    if loc.startswith(("http://", "https://")):
        try:
            resp = urllib.request.urlopen(loc, timeout=60)
        except urllib.error.HTTPError as e:
            # A CDN in front of a private bucket answers 403, not 404, for a missing object.
            if e.code in (403, 404):
                raise NotFound(f"could not read {loc}: not found (HTTP {e.code})") from e
            raise CliError(f"could not read {loc}: HTTP {e.code}") from e
        except urllib.error.URLError as e:
            raise CliError(f"could not read {loc}: {e.reason}") from e
        return resp, resp.close
    path = loc.removeprefix("file://")
    try:
        f = open(path, "rb")
    except FileNotFoundError as e:
        raise NotFound(f"could not read {path}: not found") from e
    except OSError as e:
        raise CliError(f"could not read {path}: {e.strerror}") from e
    return f, f.close


def _read(loc: str) -> bytes:
    stream, done = _open(loc)
    try:
        data = stream.read()
    finally:
        done()
    return data


class _NoBar:
    def update(self, n: int) -> None:
        pass

    def set_postfix_str(self, s: str) -> None:
        pass

    def close(self) -> None:
        pass


class ProgressBar:
    """A byte-count progress bar on stderr, safe to update from worker threads.

    Draws nothing off a terminal.
    """

    def __init__(self, total: int, desc: str):
        live = sys.stderr.isatty()
        self._bar = (
            tqdm(
                total=total,
                desc=desc,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                file=sys.stderr,
                dynamic_ncols=True,
            )
            if live
            else _NoBar()
        )
        self._lock = threading.Lock()

    def update(self, n: int) -> None:
        with self._lock:
            self._bar.update(n)

    def set_postfix_str(self, s: str) -> None:
        with self._lock:
            self._bar.set_postfix_str(s)

    def close(self) -> None:
        self._bar.close()


def _download(
    loc: str, dest: Path, want_sha: str, want_size: int, on_bytes=lambda n: None
) -> None:
    """Stream `loc` to `dest`, hashing as it goes; `dest` only appears once verified.

    `on_bytes(n)` is told of each block as it lands, and given back what a failed attempt counted.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last: Exception | None = None
    for attempt in range(RETRIES):
        h = hashlib.sha256()
        size = 0
        try:
            stream, done = _open(loc)
            try:
                with part.open("wb") as out:
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        h.update(block)
                        size += len(block)
                        out.write(block)
                        on_bytes(len(block))
            finally:
                done()
            if size != want_size or h.hexdigest() != want_sha:
                raise CliError(
                    f"{loc}: got {size} bytes with sha256 {h.hexdigest()}, the index says "
                    f"{want_size} bytes with sha256 {want_sha}. If the build was republished "
                    "recently, the server may still be serving the old file: retry in an hour"
                )
            os.replace(part, dest)
            return
        except NotFound:
            part.unlink(missing_ok=True)
            on_bytes(-size)
            raise
        except (CliError, OSError, http.client.HTTPException) as e:
            on_bytes(-size)
            # HTTPException: e.g. IncompleteRead, a connection dropped mid-body.
            last = e if isinstance(e, CliError) else CliError(f"{loc}: {e!r}")
            part.unlink(missing_ok=True)
            if attempt + 1 < RETRIES:
                time.sleep(2**attempt)
    assert last is not None
    raise last


# --------------------------------------------------------------------------- index
def index_location(arg: str | None) -> str:
    if arg:
        return arg
    if os.environ.get(INDEX_ENV):
        return os.environ[INDEX_ENV]
    return DEFAULT_INDEX


def load_index(loc: str) -> dict:
    try:
        index = json.loads(_read(loc))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise CliError(f"{loc} is not valid JSON: {e}") from e
    return _check_index(index, loc)


def files_base(index: dict, loc: str) -> str:
    return index.get("base_url") or _parent(loc)


# --------------------------------------------------------------------------- local state
def artifact_root(arg: str | None) -> Path:
    return Path(arg or os.environ.get(ROOT_ENV) or DEFAULT_ROOT).expanduser()


def _read_stamp(dest: Path) -> dict:
    try:
        return json.loads((dest / STAMP).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def local_status(entry: dict, dest: Path) -> str:
    if not (dest / "pipeline.json").exists():
        return ""
    stamp = _read_stamp(dest).get("files", {})
    want = {rel: f["sha256"] for rel, f in entry["files"].items()}
    if not stamp:
        return "local"
    complete = all(
        (dest / rel).is_file() and (dest / rel).stat().st_size == f["size"]
        for rel, f in entry["files"].items()
    )
    return "pulled" if stamp == want and complete else "outdated"


# --------------------------------------------------------------------------- commands
def _human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    raise AssertionError


def _size(entry: dict) -> int:
    return sum(f["size"] for f in entry["files"].values())


def _ladder(entry: dict) -> str:
    """The decode ladder, and the prefill one when it differs (`decode/prefill`)."""
    decode = entry.get("context_buckets") or []
    prefill = entry.get("prefill_context_buckets") or decode
    if len(decode) <= 1 and len(prefill) <= 1:
        return "-"
    fmt = lambda ladder: ",".join(map(str, ladder)) if len(ladder) > 1 else "-"  # noqa: E731
    return fmt(decode) if prefill == decode else f"{fmt(decode)}/{fmt(prefill)}"


def _chunks(entry: dict) -> str:
    """Prefill chunk size: one number, or one per prefill bucket when they differ."""
    per_bucket = entry.get("bucket_chunk_lens") or []
    if len(set(per_bucket)) > 1:
        return ",".join(map(str, per_bucket))
    chunk = entry.get("chunk_len")
    return str(chunk) if chunk else "-"


# Measured performance, attached when a build is published, as
# {"perf": {"output_tok_s": 103.4, "ttft_s": 3.19, "tpot_ms": 65.2, ...}}: (column, key, format).
PERF_COLUMNS = (
    ("TOK/S", "output_tok_s", "{:.1f}"),
    ("TTFT", "ttft_s", "{:.2f} s"),
    ("TPOT", "tpot_ms", "{:.1f} ms"),
)


def _perf(entry: dict, key: str, fmt: str) -> str:
    value = (entry.get("perf") or {}).get(key)
    return fmt.format(value) if isinstance(value, (int, float)) else "-"


def cmd_list(args) -> int:
    loc = index_location(args.index)
    index = load_index(loc)
    root = artifact_root(args.root)
    rows = sorted(index["artifacts"].items())
    if args.json:
        out = {
            name: {k: v for k, v in entry.items() if k != "files"}
            | {"size": _size(entry), "status": local_status(entry, root / name)}
            for name, entry in rows
        }
        print(json.dumps(out, indent=2))
        return 0
    header = (
        ("NAME", "MODEL", "CONTEXT", "DBS/PBS", "BUCKETS", "CHUNK")
        + tuple(col for col, _, _ in PERF_COLUMNS)
        + ("SIZE", "LOCAL")
    )
    table: list[tuple[str, ...]] = [header]
    for name, entry in rows:
        table.append(
            (
                name,
                entry.get("repo_id", "?"),
                str(entry.get("context_len", "?")),
                f"{entry.get('decode_batch_size', '?')}/{entry.get('prefill_batch_size', '?')}",
                _ladder(entry),
                _chunks(entry),
                *(_perf(entry, key, fmt) for _, key, fmt in PERF_COLUMNS),
                _human(_size(entry)),
                local_status(entry, root / name) or "-",
            )
        )
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]
    for r in table:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
    sys.stdout.flush()  # the table, then where it came from (stderr, so pipes get only the table)
    print(f"\nindex: {loc}", file=sys.stderr)
    return 0


def _entry(index: dict, name: str, loc: str) -> dict:
    try:
        return index["artifacts"][name]
    except KeyError:
        raise CliError(
            f"no build named {name!r} in {loc}; `vllm-axelera-artifacts list` shows them"
        ) from None


def cmd_info(args) -> int:
    loc = index_location(args.index)
    index = load_index(loc)
    entry = _entry(index, args.name, loc)
    shown = {k: v for k, v in entry.items() if k != "files"}
    shown["files"] = len(entry["files"])
    shown["size"] = _human(_size(entry))
    shown["source"] = _join(files_base(index, loc), args.name)
    shown["local"] = local_status(entry, artifact_root(args.root) / args.name) or "-"
    shown["license"] = (
        f"vllm-axelera-artifacts license {args.name}" if LICENSE_FILE in entry["files"] else "-"
    )
    print(json.dumps(shown, indent=2))
    return 0


def cmd_license(args) -> int:
    loc = index_location(args.index)
    index = load_index(loc)
    entry = _entry(index, args.name, loc)
    f = entry["files"].get(LICENSE_FILE)
    if f is None:
        raise CliError(f"{args.name} comes with no {LICENSE_FILE}")
    # The pulled copy if it is the one the index lists, else that one file from the index.
    local = artifact_root(args.root) / args.name / LICENSE_FILE
    data = local.read_bytes() if local.is_file() else b""
    if hashlib.sha256(data).hexdigest() != f["sha256"]:
        src = _join(files_base(index, loc), args.name, LICENSE_FILE)
        data = _read(src)
        if len(data) != f["size"] or hashlib.sha256(data).hexdigest() != f["sha256"]:
            raise CliError(f"{src}: does not match the index (sha256 or size)")
    sys.stdout.write(data.decode("utf-8", errors="replace"))
    return 0


def pull_one(index: dict, loc: str, name: str, root: Path, jobs: int) -> Path:
    entry = _entry(index, name, loc)
    dest = root / name
    dest.mkdir(parents=True, exist_ok=True)
    staging = dest / STAGING
    src = _join(files_base(index, loc), name)
    want = entry["files"]
    stamp = _read_stamp(dest)

    def checked(key: str) -> dict[str, str]:
        # The stamp is ours, but check it like the index: it decides what gets deleted.
        out: dict[str, str] = {}
        recorded = stamp.get(key, {})
        for rel, sha in recorded.items() if isinstance(recorded, dict) else ():
            try:
                out[_check_rel(rel, str(dest / STAMP))] = sha
            except CliError as e:
                print(f"warning: ignoring {e}", file=sys.stderr)
        return out

    verified = checked("files")  # in place
    staged = checked("staged")  # downloaded and verified, under STAGING, not yet in place
    targets = {rel: _inside(dest, rel) for rel in set(want) | set(verified)}
    incoming = {rel: _inside(staging, rel) for rel in want}

    def matches(rel: str, f: dict, record: dict[str, str], path: Path) -> bool:
        return (
            record.get(rel) == f["sha256"] and path.is_file() and path.stat().st_size == f["size"]
        )

    # What changes: files that differ from the index, and files a previous pull of this build put
    # here that the index no longer lists (a stale graph left beside a new pipeline.json would be
    # loaded by name). Files we did not put here stay.
    changed = {rel: f for rel, f in want.items() if not matches(rel, f, verified, targets[rel])}
    stale = sorted(set(verified) - set(want))
    todo = [(rel, f) for rel, f in changed.items() if not matches(rel, f, staged, incoming[rel])]
    total = sum(f["size"] for _, f in todo)
    print(
        f"pulling {name} -> {dest}: {len(todo)} of {len(want)} file(s), {_human(total)}",
        file=sys.stderr,
    )

    failed: list[str] = []
    bar = ProgressBar(total, name)

    def fetch(item: tuple[str, dict]) -> None:
        rel, f = item
        try:
            _download(_join(src, rel), incoming[rel], f["sha256"], f["size"], bar.update)
        except (CliError, OSError) as e:
            failed.append(str(e))
            return
        staged[rel] = f["sha256"]

    # New files go to STAGING first, so a failed or interrupted pull (a stale CDN copy, Ctrl-C)
    # leaves the build in place as it was. The stamp is written however this ends, so a rerun
    # skips every file already verified, including those the workers finish while the pool
    # shuts down.
    try:
        with ThreadPoolExecutor(jobs) as pool:
            futures = [pool.submit(fetch, i) for i in todo]
            try:
                for future in futures:
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
            finally:
                bar.close()
        if failed:
            raise CliError(f"{len(failed)} file(s) of {name} failed, e.g. {failed[0]}")
        if changed or stale:
            # Everything is verified: swap it in. The plugin only sees a build with a
            # pipeline.json, so it goes first and comes back last; the swap is local renames.
            manifest = targets.get("pipeline.json")
            if manifest is not None and "pipeline.json" not in changed and manifest.is_file():
                incoming["pipeline.json"].parent.mkdir(parents=True, exist_ok=True)
                os.replace(manifest, incoming["pipeline.json"])
                changed["pipeline.json"] = want["pipeline.json"]
                staged["pipeline.json"] = want["pipeline.json"]["sha256"]
            elif manifest is not None:
                manifest.unlink(missing_ok=True)
                verified.pop("pipeline.json", None)
            for rel in stale:
                targets[rel].unlink(missing_ok=True)
                del verified[rel]
            for rel in sorted(changed, key=lambda r: r == "pipeline.json"):
                targets[rel].parent.mkdir(parents=True, exist_ok=True)
                os.replace(incoming[rel], targets[rel])
                verified[rel] = staged.pop(rel)
        shutil.rmtree(staging, ignore_errors=True)
        staged.clear()
    finally:
        (dest / STAMP).write_text(
            json.dumps(
                {"name": name, "index": loc, "files": verified, "staged": staged},
                indent=1,
                sort_keys=True,
            )
        )
    return dest


def cmd_pull(args) -> int:
    loc = index_location(args.index)
    index = load_index(loc)
    root = artifact_root(args.root)
    for name in args.names:
        name = name.rstrip("/")
        dest = pull_one(index, loc, name, root, args.jobs)
        if (dest / LICENSE_FILE).is_file():
            print(f"{name} is licensed under the terms in {dest / LICENSE_FILE}", file=sys.stderr)
        print(f"done; serve it with: ARTIFACT={dest} scripts/serve.sh", file=sys.stderr)
    return 0


# --------------------------------------------------------------------------- describing a build
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def describe_build(build: Path, jobs: int = JOBS) -> dict:
    """The index entry for a local build directory: its shape and every file it serves
    (publishing builds an index from these)."""
    manifest_path = build / "pipeline.json"
    if not manifest_path.is_file():
        raise CliError(f"{build} has no pipeline.json")
    manifest = json.loads(manifest_path.read_text())
    entry = {k: manifest[k] for k in SHAPE_KEYS if manifest.get(k) is not None}
    # Older manifests call the decode batch `batch_size` (see vllm_axelera.pipeline).
    if "decode_batch_size" not in entry and "batch_size" in manifest:
        entry["decode_batch_size"] = manifest["batch_size"]
    entry.setdefault("prefill_batch_size", 1)
    paths = sorted(
        p
        for p in build.rglob("*")
        if p.is_file()
        and p.name not in EXCLUDED_FILES
        and p.name != STAMP
        and not p.name.endswith(".part")
        and p.relative_to(build).parts[0] not in (*EXCLUDED_DIRS, STAGING)
    )
    with ThreadPoolExecutor(jobs) as pool:
        hashes = list(pool.map(_sha256, paths))
    entry["files"] = {
        p.relative_to(build).as_posix(): {"sha256": h, "size": p.stat().st_size}
        for p, h in zip(paths, hashes)
    }
    return entry


# --------------------------------------------------------------------------- main
def _positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {n}")
    return n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vllm-axelera-artifacts",
        description="List and download prebuilt Europa artifacts from an artifact index.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--index",
        help=f"index URL, s3:// URI or path (default: ${INDEX_ENV}, else {DEFAULT_INDEX})",
    )
    common.add_argument(
        "--root", help=f"artifact root (default: ${ROOT_ENV}, else {DEFAULT_ROOT})"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("list", parents=[common], help="list the builds in the index")
    s.add_argument("--json", action="store_true", help="machine-readable output")
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("info", parents=[common], help="show one build's index entry")
    s.add_argument("name")
    s.set_defaults(fn=cmd_info)

    s = sub.add_parser("pull", parents=[common], help="download builds into the artifact root")
    s.add_argument("names", nargs="+", metavar="NAME")
    s.add_argument("--jobs", type=_positive, default=JOBS, help=f"parallel downloads ({JOBS})")
    s.set_defaults(fn=cmd_pull)

    s = sub.add_parser("license", parents=[common], help="print a build's license terms")
    s.add_argument("name")
    s.set_defaults(fn=cmd_license)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
