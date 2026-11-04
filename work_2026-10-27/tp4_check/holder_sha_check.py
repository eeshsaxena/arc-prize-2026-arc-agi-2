# TP4 check, part 1: is the Kaggle bundle's vLLM holder byte-identical to upstream v0.27.1?
# READ-ONLY. Lists the output files of the bundle kernel eeshsaxena/qwen38-vllm0271-py312 (the kernel the hybrid
# notebooks attach), then reads ONLY the zip central directory and the one member
# vllm/v1/sample/thinking_budget_state.py of the bundle's vllm wheel through HTTP Range requests (a few MB at most,
# never the 313 MB wheel). Prints file names and sizes, never URLs (they are signed) or credentials.
# Usage: python -I holder_sha_check.py <out_dir>   (out_dir: a NEW empty dir for the extracted holder + RECORD line)
import base64, hashlib, io, json, os, sys, zipfile

UPSTREAM = "f73274268a72988a540e7e58ec5bdfb1515fcb689da4bf2e6b60017d8f28f99c"
PYPI_X86 = ("vllm-0.27.1-cp38-abi3-manylinux_2_28_x86_64.whl", 312887766,
            "98e9fc2a1ed8549a733c9d1b242e2002b82367da9e29e37801761438cb3a2670")
MEMBER = "vllm/v1/sample/thinking_budget_state.py"


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file via HTTP Range (requests)."""

    def __init__(self, url, size):
        import requests
        self.s, self.url, self.size, self.pos, self.fetched = requests.Session(), url, size, 0, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 8 << 20:
            raise RuntimeError(f"refusing a {n}-byte range read (cap 8 MB)")
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=60)
        if r.status_code != 206:
            raise RuntimeError(f"range read not honoured (HTTP {r.status_code})")
        b = r.content
        self.pos += len(b)
        self.fetched += len(b)
        return b

    def readinto(self, buf):
        b = self.read(len(buf))
        buf[:len(b)] = b
        return len(b)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=False)
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    import requests
    api = KaggleApi()
    api.authenticate()
    files, token = [], None
    with api.build_kaggle_client() as k:
        while True:
            req = ApiListKernelSessionOutputRequest()
            req.user_name, req.kernel_slug, req.page_size = "eeshsaxena", "qwen38-vllm0271-py312", 200
            if token:
                req.page_token = token
            resp = k.kernels.kernels_api_client.list_kernel_session_output(req)
            files += [(f.file_name, f.url) for f in (resp.files or [])]
            token = resp.next_page_token
            if not token:
                break
    print(f"bundle output: {len(files)} files")
    whl = [(n, u) for n, u in files if os.path.basename(n).startswith("vllm-0.27.1-") and n.endswith(".whl")]
    for n, _ in files:
        if "vllm" in os.path.basename(n).lower() or n.endswith((".json", ".tar.gz")):
            print("  ", n)
    if len(whl) != 1:
        print(f"VERDICT UNKNOWN: {len(whl)} vllm-0.27.1 wheels in the bundle")
        return 2
    name, url = whl[0]
    h = requests.head(url, timeout=60, allow_redirects=True)
    size = int(h.headers.get("Content-Length", "0"))
    print(f"wheel {name}: {size} bytes (HTTP {h.status_code}); PyPI x86_64: {PYPI_X86[0]} {PYPI_X86[1]} bytes")
    if size <= 0:
        r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=60)
        size = int(r.headers.get("Content-Range", "/0").rsplit("/", 1)[1])
        print(f"  size from Content-Range: {size}")
    rf = RangeFile(url, size)
    z = zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20))
    data = z.read(MEMBER)
    sha = hashlib.sha256(data).hexdigest()
    rec_name = [i.filename for i in z.infolist() if i.filename.endswith(".dist-info/RECORD")]
    rec_line = ""
    if rec_name:
        for line in z.read(rec_name[0]).decode().splitlines():
            if line.startswith(MEMBER + ","):
                rec_line = line
    rec_sha = ""
    if rec_line:
        b64 = rec_line.split(",")[1].split("=", 1)[1]
        rec_sha = base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4)).hex()
    open(os.path.join(out, "thinking_budget_state.bundle.py"), "wb").write(data)
    res = {"wheel": name, "wheel_bytes": size, "pypi_x86_64": PYPI_X86[0], "pypi_bytes": PYPI_X86[1],
           "size_matches_pypi": size == PYPI_X86[1] and os.path.basename(name) == PYPI_X86[0],
           "member": MEMBER, "member_bytes": len(data), "member_sha256": sha, "record_line": rec_line,
           "record_sha256": rec_sha, "upstream_v0271_sha256": UPSTREAM, "identical_to_upstream": sha == UPSTREAM,
           "bytes_fetched_by_range": rf.fetched}
    json.dump(res, open(os.path.join(out, "holder_sha_result.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("VERDICT", "IDENTICAL (install_tb_patch will patch)" if sha == UPSTREAM else "DIFFERENT (TB0 will FAIL)")
    return 0 if sha == UPSTREAM else 1


if __name__ == "__main__":
    sys.exit(main())
