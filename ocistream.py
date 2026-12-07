#!/usr/bin/env python3
"""Build llama.cpp + model container images in a registry without ever storing the model on local disk.

  ocistream.py files    --hf-repo R --quant Q [--revision C] [--mmproj F]  JSON list of the quant's GGUF files
                                                                           (+ the vision projector F, e.g. mmproj-F16.gguf)
  ocistream.py push-file --target ghcr.io/o/n --hf-repo R --path P [--revision C]
        stream one GGUF from Hugging Face into a registry layer (tar, gzip) and tag it file-<sha16>; skipped when that
        tag exists. The file's sha256 is checked against Hugging Face's while streaming: no tag on mismatch.
  ocistream.py stitch   --target ghcr.io/o/n --tag T --base docker.io/vastai/llama-cpp:X --hf-repo R --quant Q
        image = base layers (copied registry to registry when missing) + the quant's file layers (pushed if missing)
        + a small layer with llama.sh patched to start llama-server with -m $LLAMA_MODEL_PATH (and --mmproj
        $LLAMA_MMPROJ_PATH when the image has one: --mmproj F). Only manifests and configs are written; no layer is
        downloaded or recompressed. --tag takes several tags: a,b,c

Auth: REGISTRY_USER / REGISTRY_TOKEN for the target (ghcr: any user + a token with write:packages), HF_TOKEN for
Hugging Face (optional for public repos). Standard library only.
"""
import argparse, base64, gzip, hashlib, io, json, os, re, sys, tarfile, threading, time, queue
import urllib.error, urllib.parse, urllib.request

CHUNK = 64 << 20          # registry upload chunk
READ = 8 << 20            # download read size
OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
OCI_CONFIG = "application/vnd.oci.image.config.v1+json"
OCI_LAYER = "application/vnd.oci.image.layer.v1.tar+gzip"
ACCEPT = ",".join([OCI_MANIFEST, "application/vnd.docker.distribution.manifest.v2+json",
                   "application/vnd.oci.image.index.v1+json",
                   "application/vnd.docker.distribution.manifest.list.v2+json"])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


class Fail(Exception):
    pass


# ------------------------------------------------------------------ registry client
class Registry:
    """Minimal OCI distribution client: token auth on 401, blob HEAD/GET/mount/chunked upload, manifests."""

    def __init__(self, ref, user=None, password=None):
        m = re.match(r"^(?:([^/]+\.[^/]+|localhost(?::\d+)?)/)?([^:@]+)(?::([^@]+))?(?:@(.+))?$", ref)
        if not m:
            raise Fail(f"bad image reference {ref}")
        host, name, self.tag, self.digest = m.groups()
        host = host or "docker.io"
        if host == "docker.io":
            host, name = "registry-1.docker.io", name if "/" in name else f"library/{name}"
        self.host, self.name = host, name
        self.user, self.password = user, password
        self.token = None

    def _auth(self, challenge, push):
        params = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
        q = {"service": params.get("service", ""),
             "scope": f"repository:{self.name}:{'pull,push' if push else 'pull'}"}
        req = urllib.request.Request(params["realm"] + "?" + urllib.parse.urlencode(q))
        if self.user and self.password:
            req.add_header("Authorization", "Basic " + base64.b64encode(f"{self.user}:{self.password}".encode()).decode())
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.load(r)
        self.token = d.get("token") or d.get("access_token")

    def req(self, method, path, data=None, headers=None, push=False, ok=(200, 201, 202, 204), stream=False):
        url = path if path.startswith("http") else f"https://{self.host}/v2/{self.name}/{path}"
        for attempt in range(6):
            r = urllib.request.Request(url, data=data, headers=dict(headers or {}), method=method)
            if self.token and urllib.parse.urlparse(url).hostname == self.host:
                # unredirected: urllib must not forward the registry token when a blob GET redirects to S3/CDN
                # (S3 rejects a signed URL that also carries an Authorization header)
                r.add_unredirected_header("Authorization", f"Bearer {self.token}")
            try:
                resp = urllib.request.urlopen(r, timeout=300)
            except urllib.error.HTTPError as e:
                if e.code == 401 and attempt < 2:
                    self._auth(e.headers.get("WWW-Authenticate", ""), push)
                    continue
                if e.code in (429, 500, 502, 503, 504) and attempt < 5:
                    time.sleep(3 * (attempt + 1))
                    continue
                if e.code in ok:
                    return e
                raise Fail(f"{method} {url.split('?')[0]}: HTTP {e.code} {e.read()[:300]!r}")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < 5:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise Fail(f"{method} {url.split('?')[0]}: {e}")
            if stream:
                return resp
            with resp:
                resp.body = resp.read()
            return resp
        raise Fail(f"{method} {url}: retries exhausted")

    def has_blob(self, digest):
        try:
            self.req("HEAD", f"blobs/{digest}", ok=(200,), push=True)
            return True
        except Fail as e:
            if "HTTP 404" in str(e):
                return False
            raise

    def manifest(self, ref):
        r = self.req("GET", f"manifests/{ref}", headers={"Accept": ACCEPT})
        return json.loads(r.body), r.headers.get("Docker-Content-Digest")

    def has_manifest(self, ref):
        try:
            self.req("HEAD", f"manifests/{ref}", headers={"Accept": ACCEPT}, ok=(200,), push=True)
            return True
        except Fail as e:
            if "HTTP 404" in str(e):
                return False
            raise

    def put_manifest(self, ref, manifest):
        body = json.dumps(manifest, separators=(",", ":")).encode()
        self.req("PUT", f"manifests/{ref}", body, {"Content-Type": manifest["mediaType"]}, push=True)
        return "sha256:" + hashlib.sha256(body).hexdigest()

    def put_blob(self, data: bytes):
        d = "sha256:" + hashlib.sha256(data).hexdigest()
        if not self.has_blob(d):
            loc = self._loc(self.req("POST", "blobs/uploads/", b"", push=True))
            sep = "&" if "?" in loc else "?"
            self.req("PUT", f"{loc}{sep}digest={d}", data, {"Content-Type": "application/octet-stream"}, push=True)
        return d, len(data)

    def _loc(self, resp):
        loc = resp.headers["Location"]
        return loc if loc.startswith("http") else f"https://{self.host}{loc}"

    def upload_stream(self, chunks):
        """Upload an iterator of bytes as ONE streamed PATCH (chunked transfer encoding), like docker push does:
        ghcr refuses Content-Range chunks over 4 MiB. Returns (digest, size). Not retried here (the iterator is
        consumed); callers retry the whole blob."""
        loc = self._loc(self.req("POST", "blobs/uploads/", b"", push=True))
        h, n, t0, last = hashlib.sha256(), [0], time.time(), [0]

        def body():
            for c in chunks:
                h.update(c)
                n[0] += len(c)
                if n[0] - last[0] >= 1 << 30:
                    log(f"  uploaded {n[0] / 1e9:.1f} GB ({n[0] / 1e6 / max(time.time() - t0, 1):.0f} MB/s)")
                    last[0] = n[0]
                yield c
        hdr = {"Content-Type": "application/octet-stream", "Authorization": f"Bearer {self.token}"}
        try:
            with urllib.request.urlopen(urllib.request.Request(loc, data=body(), headers=hdr, method="PATCH"),
                                        timeout=600) as r:
                loc = self._loc(r)
        except urllib.error.HTTPError as e:
            raise Fail(f"streamed PATCH: HTTP {e.code} {e.read()[:300]!r}")
        d = "sha256:" + h.hexdigest()
        sep = "&" if "?" in loc else "?"
        self.req("PUT", f"{loc}{sep}digest={d}", b"", {"Content-Type": "application/octet-stream"}, push=True)
        return d, n[0]

    def mount(self, digest, from_name):
        r = self.req("POST", f"blobs/uploads/?mount={digest}&from={from_name}", b"", push=True)
        return r.status == 201


def rechunk(it, size=CHUNK):
    buf = bytearray()
    for b in it:
        buf += b
        while len(buf) >= size:
            yield bytes(buf[:size])
            del buf[:size]
    if buf:
        yield bytes(buf)


# ------------------------------------------------------------------ Hugging Face
def hf_headers():
    t = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {t}"} if t else {}


def hf_revision(repo, revision):
    if re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        return revision
    r = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/revision/{revision or 'main'}",
                               headers=hf_headers())
    with urllib.request.urlopen(r, timeout=60) as resp:
        return json.load(resp)["sha"]


def hf_files(repo, quant, revision, include=None, mmproj=None):
    """The quant's GGUF files (shards in order), then the vision projector `mmproj` (a file name in the repo) if given."""
    rev = hf_revision(repo, revision)
    r = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true",
                               headers=hf_headers())
    with urllib.request.urlopen(r, timeout=60) as resp:
        tree = json.load(resp)
    pat = re.compile(rf"(^|/)[^/]*-{re.escape(quant)}(-\d{{5}}-of-\d{{5}})?\.gguf$")
    files = sorted(({"path": f["path"], "size": f["size"], "sha256": f["lfs"]["oid"], "revision": rev}
                    for f in tree if f.get("type") == "file" and f.get("lfs") and pat.search(f["path"])
                    and (not include or re.search(include, f["path"]))),
                   key=lambda f: f["path"])
    if not files:
        raise Fail(f"no GGUF for quant {quant} in {repo}@{rev}")
    if mmproj:
        mm = [{"path": f["path"], "size": f["size"], "sha256": f["lfs"]["oid"], "revision": rev, "mmproj": True}
              for f in tree if f.get("type") == "file" and f.get("lfs") and f["path"] == mmproj]
        if not mm:
            raise Fail(f"vision projector {mmproj} not in {repo}@{rev}")
        files += mm
    return files


def hf_stream(repo, path, rev, size):
    """Yield the file's bytes; reconnects with a Range request after a dropped connection."""
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"
    off, tries = 0, 0
    while off < size:
        h = hf_headers()
        if off:
            h["Range"] = f"bytes={off}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
                if off and r.status != 206:
                    raise Fail("server ignored the Range request")
                while True:
                    b = r.read(READ)
                    if not b:
                        break
                    off += len(b)
                    yield b
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            tries += 1
            if tries > 8:
                raise Fail(f"download of {path} failed at {off} bytes: {e}")
            log(f"  download dropped at {off / 1e9:.2f} GB ({e}); resuming")
            time.sleep(5 * tries)
    if off != size:
        raise Fail(f"{path}: got {off} bytes, expected {size}")


# ------------------------------------------------------------------ layers
def tar_header(name, size=0, mode=0o644, isdir=False, mtime=0):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mode, ti.mtime, ti.uid, ti.gid = (0 if isdir else size), mode, mtime, 0, 0
    ti.type = tarfile.DIRTYPE if isdir else tarfile.REGTYPE
    return ti.tobuf(tarfile.PAX_FORMAT)


class Hashing:
    """Wraps a byte iterator, hashing what passes through."""

    def __init__(self, it):
        self.it, self.h, self.n = it, hashlib.sha256(), 0

    def __iter__(self):
        for b in self.it:
            self.h.update(b)
            self.n += len(b)
            yield b


def gzip_stream(it, level):
    z = __import__("zlib").compressobj(level, 8, 31)      # wbits 31 = gzip container
    for b in it:
        out = z.compress(b)
        if out:
            yield out
    yield z.flush()


def file_layer_stream(data_it, dest, size, file_sha):
    """tar(models/ dir + one file) as bytes, checking the file's sha256 on the way."""
    h = hashlib.sha256()
    yield tar_header(os.path.dirname(dest).lstrip("/") + "/", isdir=True, mode=0o755)
    yield tar_header(dest.lstrip("/"), size)
    n = 0
    for b in data_it:
        h.update(b)
        n += len(b)
        yield b
    if h.hexdigest() != file_sha:
        raise Fail(f"sha256 mismatch for {dest}: got {h.hexdigest()}, Hugging Face says {file_sha}")
    yield b"\0" * ((512 - n % 512) % 512) + b"\0" * 1024


def config_blob(diff_ids, labels=None, base=None, env=(), history=()):
    if base is None:
        cfg = {"architecture": "amd64", "os": "linux", "config": {}, "rootfs": {"type": "layers", "diff_ids": []},
               "history": []}
    else:
        cfg = json.loads(json.dumps(base))
    cfg["rootfs"]["diff_ids"] = list(cfg["rootfs"].get("diff_ids", [])) + list(diff_ids)
    c = cfg.setdefault("config", {})
    if labels:
        c["Labels"] = {**(c.get("Labels") or {}), **labels}
    if env:
        keys = {e.split("=", 1)[0] for e in env}
        c["Env"] = [e for e in (c.get("Env") or []) if e.split("=", 1)[0] not in keys] + list(env)
    cfg["history"] = list(cfg.get("history", [])) + [{"created": now(), "created_by": h} for h in history]
    cfg["created"] = now()
    return json.dumps(cfg, separators=(",", ":")).encode()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def file_tag(sha):
    return f"file-{sha[:16]}"


# ------------------------------------------------------------------ commands
def target_registry(ref):
    return Registry(ref, os.environ.get("REGISTRY_USER", "x"), os.environ.get("REGISTRY_TOKEN"))


def push_file(target, repo, f, level, dest_dir="/models"):
    """Stream one HF file into a single-layer image tagged file-<sha16>. Returns (layer descriptor, diff_id, stored
    path). The layer is shared by content: a file identical in two quants is stored once, under the name of the quant
    that pushed it first, so stitch adds a symlink for the other name."""
    reg = target_registry(target)
    tag = file_tag(f["sha256"])
    if reg.has_manifest(tag):
        log(f"{f['path']}: already in the registry as :{tag}")
        return layer_of(reg, tag)
    dest = f"{dest_dir}/{os.path.basename(f['path'])}"
    level = int(level)
    log(f"{f['path']}: streaming {f['size'] / 1e9:.2f} GB -> {reg.host}/{reg.name}:{tag} (gzip level {level})")
    t0 = time.time()
    raw = Hashing(file_layer_stream(hf_stream(repo, f["path"], f["revision"], f["size"]), dest, f["size"],
                                    f["sha256"]))
    digest, size = reg.upload_stream(rechunk(gzip_stream(raw, level)))
    diff_id = "sha256:" + raw.h.hexdigest()
    labels = {"org.opencontainers.image.source": os.environ.get("IMAGE_SOURCE", ""),
              "qwen4.file": f["path"], "qwen4.sha256": f["sha256"], "qwen4.hf": f"{repo}@{f['revision']}",
              "qwen4.dest": dest}
    cdig, csize = reg.put_blob(config_blob([diff_id], labels))
    layer = {"mediaType": OCI_LAYER, "digest": digest, "size": size}
    reg.put_manifest(tag, {"schemaVersion": 2, "mediaType": OCI_MANIFEST,
                           "config": {"mediaType": OCI_CONFIG, "digest": cdig, "size": csize}, "layers": [layer]})
    dt = time.time() - t0
    log(f"{f['path']}: done in {dt:.0f} s ({f['size'] / 1e6 / dt:.0f} MB/s), layer {size / 1e9:.2f} GB "
        f"({100 * size / max(raw.n, 1):.1f}% of the tar)")
    return layer, diff_id, dest


def layer_of(reg, tag):
    """(layer descriptor, diff_id, path stored in the layer) of a file-<sha16> image."""
    m, _ = reg.manifest(tag)
    cfg = json.loads(reg.req("GET", f"blobs/{m['config']['digest']}").body)
    return m["layers"][0], cfg["rootfs"]["diff_ids"][0], (cfg["config"].get("Labels") or {}).get("qwen4.dest")


def platform_manifest(reg, ref):
    m, d = reg.manifest(ref)
    if "manifests" in m:
        d = next(x["digest"] for x in m["manifests"]
                 if x.get("platform", {}).get("os") == "linux" and x.get("platform", {}).get("architecture") == "amd64")
        m, _ = reg.manifest(d)
    return m, d


def copy_blob(src, dst, desc):
    if dst.has_blob(desc["digest"]):
        return
    if src.host == dst.host and dst.mount(desc["digest"], src.name):
        return
    resp = src.req("GET", f"blobs/{desc['digest']}", stream=True)
    with resp:
        d, n = dst.upload_stream(rechunk(iter(lambda: resp.read(READ), b"")))
    if d != desc["digest"]:
        raise Fail(f"copied blob digest {d} != {desc['digest']}")
    log(f"  copied base layer {desc['digest'][:19]} ({n / 1e6:.0f} MB)")


PATCH_FROM = ('if [[ -n "${LLAMA_MODEL:-}" ]]; then', 'pty llama-server -hf "$LLAMA_MODEL" ${llama_args} 2>&1')
PATCH_TO = ('if [[ -n "${LLAMA_MODEL:-}${LLAMA_MODEL_PATH:-}" ]]; then',
            '# qwen4-image: a model baked into the image (LLAMA_MODEL_PATH) is loaded from disk, never downloaded\n'
            '  if [[ -n "${LLAMA_MODEL_PATH:-}" ]]; then model_arg=(-m "$LLAMA_MODEL_PATH"); '
            'else model_arg=(-hf "$LLAMA_MODEL"); fi\n'
            '  if [[ -n "${LLAMA_MMPROJ_PATH:-}" ]]; then model_arg+=(--mmproj "$LLAMA_MMPROJ_PATH"); fi\n'
            '  pty llama-server "${model_arg[@]}" ${llama_args} 2>&1')


def patched_llama_sh(src, manifest):
    """Read /opt/supervisor-scripts/llama.sh from the base (newest layer first) and patch it. Fails loudly when the
    lines to replace are not there (Vast changed the script)."""
    for desc in reversed(manifest["layers"]):
        if desc["size"] > 2e9:
            continue
        resp = src.req("GET", f"blobs/{desc['digest']}", stream=True)
        with resp, tarfile.open(fileobj=resp, mode="r|*") as t:
            for ti in t:
                if ti.name.lstrip("./") == "opt/supervisor-scripts/llama.sh" and ti.isfile():
                    text = t.extractfile(ti).read().decode()
                    for a, b in zip(PATCH_FROM, PATCH_TO):
                        if text.count(a) != 1:
                            raise Fail(f"llama.sh in the base no longer contains exactly one {a!r}; update PATCH_FROM")
                        text = text.replace(a, b)
                    return text.encode(), ti.mode
    raise Fail("opt/supervisor-scripts/llama.sh not found in the base image")


def small_layer(files, links=()):
    """gzip(tar) of [(path, bytes, mode)] plus symlinks [(path, target)] -> (bytes, diff_id)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as t:
        for path, data, mode in files:
            ti = tarfile.TarInfo(path)
            ti.size, ti.mode, ti.mtime = len(data), mode, 0
            t.addfile(ti, io.BytesIO(data))
        for path, target in links:
            ti = tarfile.TarInfo(path)
            ti.type, ti.linkname, ti.mode, ti.mtime = tarfile.SYMTYPE, target, 0o777, 0
            t.addfile(ti)
    raw = raw.getvalue()
    return gzip.compress(raw, 9, mtime=0), "sha256:" + hashlib.sha256(raw).hexdigest()


def stitch(a):
    dst = target_registry(a.target)
    files = hf_files(a.hf_repo, a.quant, a.revision, a.include, a.mmproj)
    layers = [push_file(a.target, a.hf_repo, f, a.gzip_level) for f in files]
    src = Registry(a.base)
    bm, bdigest = platform_manifest(src, src.digest or src.tag)
    bcfg = json.loads(src.req("GET", f"blobs/{bm['config']['digest']}").body)
    log(f"base {a.base} ({bdigest[:19]}): {len(bm['layers'])} layers, "
        f"{sum(l['size'] for l in bm['layers']) / 1e9:.2f} GB")
    for desc in bm["layers"]:
        copy_blob(src, dst, desc)
    new_layers, diff_ids, history = [], [], []
    links = []
    for f, (desc, diff, stored) in zip(files, layers):
        want = f"/models/{os.path.basename(f['path'])}"
        new_layers.append(desc)
        diff_ids.append(diff)
        history.append(f"qwen4-image: {stored or want} ({f['sha256'][:16]})")
        if stored and stored != want:
            if os.path.dirname(stored) != os.path.dirname(want):
                raise SystemExit(f"{f['path']}: shared layer stores it at {stored}, not next to {want}")
            links.append((want.lstrip("/"), os.path.basename(stored)))
    if links:
        data, diff = small_layer([], links)
        d, n = dst.put_blob(data)
        new_layers.append({"mediaType": OCI_LAYER, "digest": d, "size": n})
        diff_ids.append(diff)
        history.append("qwen4-image: " + ", ".join(f"{p} -> {t}" for p, t in links)
                       + " (shard identical to another quant's, stored once)")
        log("symlinks for shared shards: " + ", ".join(f"{p} -> {t}" for p, t in links))
    if a.patch_llama_sh:
        text, mode = patched_llama_sh(src, bm)
        data, diff = small_layer([("opt/supervisor-scripts/llama.sh", text, mode)])
        d, n = dst.put_blob(data)
        new_layers.append({"mediaType": OCI_LAYER, "digest": d, "size": n})
        diff_ids.append(diff)
        history.append("qwen4-image: llama.sh starts llama-server with -m $LLAMA_MODEL_PATH when set")
    first = f"/models/{os.path.basename(files[0]['path'])}"
    mm = next((f"/models/{os.path.basename(f['path'])}" for f in files if f.get("mmproj")), None)
    labels = {"org.opencontainers.image.source": os.environ.get("IMAGE_SOURCE", ""),
              "org.opencontainers.image.base.name": a.base, "org.opencontainers.image.base.digest": bdigest,
              "qwen4.hf": f"{a.hf_repo}@{files[0]['revision']}", "qwen4.quant": a.quant,
              "qwen4.model_path": first, **({"qwen4.mmproj_path": mm} if mm else {})}
    env = [f"LLAMA_MODEL_PATH={first}", f"QWEN4_MODEL={a.hf_repo}:{a.quant}"] + ([f"LLAMA_MMPROJ_PATH={mm}"] if mm else [])
    cdig, csize = dst.put_blob(config_blob(diff_ids, labels, bcfg, env, history))
    base_layers = [{k: v for k, v in l.items() if k in ("mediaType", "digest", "size")} for l in bm["layers"]]
    manifest = {"schemaVersion": 2, "mediaType": OCI_MANIFEST,
                "config": {"mediaType": OCI_CONFIG, "digest": cdig, "size": csize},
                "layers": base_layers + new_layers}
    tags = [t for t in a.tag.split(",") if t]
    for t in tags:
        digest = dst.put_manifest(t, manifest)
    total = sum(l["size"] for l in manifest["layers"])
    log(f"pushed {dst.host}/{dst.name}:{','.join(tags)} ({digest[:19]}), {len(manifest['layers'])} layers, "
        f"{total / 1e9:.2f} GB; LLAMA_MODEL_PATH={first}")
    print(json.dumps({"image": f"{dst.host}/{dst.name}", "tags": tags, "digest": digest,
                      "size_gb": round(total / 1e9, 2), "model_path": first}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("files")
    p.add_argument("--hf-repo", required=True); p.add_argument("--quant", required=True)
    p.add_argument("--revision", default="main"); p.add_argument("--include", help="regex the file path must match")
    p.add_argument("--mmproj", help="vision projector file in the repo to add, e.g. mmproj-F16.gguf")
    p = sub.add_parser("push-file")
    p.add_argument("--target", required=True); p.add_argument("--hf-repo", required=True)
    p.add_argument("--path", required=True); p.add_argument("--revision", default="main")
    p.add_argument("--gzip-level", default="1")
    p = sub.add_parser("stitch")
    for k in ("--target", "--tag", "--base", "--hf-repo", "--quant"):
        p.add_argument(k, required=True)
    p.add_argument("--revision", default="main"); p.add_argument("--gzip-level", default="1")
    p.add_argument("--include", help="regex the file path must match")
    p.add_argument("--mmproj", help="vision projector file in the repo to bake in, e.g. mmproj-F16.gguf")
    p.add_argument("--no-patch-llama-sh", dest="patch_llama_sh", action="store_false")
    a = ap.parse_args()
    try:
        if a.cmd == "files":
            fs = hf_files(a.hf_repo, a.quant, a.revision, a.include, a.mmproj)
            print(json.dumps(fs))
        elif a.cmd == "push-file":
            rev = hf_revision(a.hf_repo, a.revision)
            d = os.path.dirname(a.path)
            r = urllib.request.Request(f"https://huggingface.co/api/models/{a.hf_repo}/tree/{rev}"
                                       + (f"/{urllib.parse.quote(d)}" if d else ""), headers=hf_headers())
            info = next((x for x in json.load(urllib.request.urlopen(r, timeout=60)) if x.get("path") == a.path), None)
            if not info or not info.get("lfs"):
                raise Fail(f"{a.path} not found (or not an LFS file) in {a.hf_repo}@{rev}")
            f = {"path": a.path, "size": info["size"], "sha256": info["lfs"]["oid"], "revision": rev}
            push_file(a.target, a.hf_repo, f, a.gzip_level)
        else:
            stitch(a)
    except Fail as e:
        log(f"ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
