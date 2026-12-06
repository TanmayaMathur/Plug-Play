"""Report paths and counts only. Never print matching material."""

import argparse
import re
import subprocess
from pathlib import Path

PATTERNS = (
    re.compile(rb"sk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{24,}"),
    re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{35})"),
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    # Azure Cognitive Services legacy common annotated key, including Speech.
    re.compile(
        rb"(?<![A-Za-z0-9])[A-Za-z0-9]{52}JQQJ99[A-Za-z0-9][A-L][A-Za-z0-9]{16}ACOG[A-Za-z0-9]{4}(?![A-Za-z0-9])"
    ),
    re.compile(
        rb"""(?i)(?:api[_ -]?key|speech[_ -]?key|subscription[_ -]?key)[^\r\n]{0,10}["'][a-z0-9]{32,}["']"""
    ),
)


def git(*args):
    return subprocess.check_output(["git", *args])


def hits(raw):
    return sum(len(p.findall(raw)) for p in PATTERNS)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--history", action="store_true")
    opts = arg.parse_args()
    found = 0
    if opts.history:
        checked = set()
        for rev in git("rev-list", "--all").decode().splitlines():
            for entry in git("ls-tree", "-r", "-z", rev).split(b"\x00"):
                if not entry:
                    continue
                meta, path = entry.split(b"\t", 1)
                digest = meta.split()[-1].decode()
                if digest in checked:
                    continue
                checked.add(digest)
                count = hits(git("cat-file", "blob", digest))
                if count:
                    found += count
                    print(f"{rev[:8]}:{path.decode(errors='replace')}: {count} redacted match(es)")
        print(f"Historical unique blobs scanned: {len(checked)}")
    else:
        paths = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split(b"\x00")
        roots = {Path(p.decode(errors="replace")) for p in paths if p}
        for path in sorted(roots):
            if path.is_file() and not path.is_symlink():
                count = hits(path.read_bytes())
                if count:
                    found += count
                    print(f"{path}: {count} redacted match(es)")
        print(f"Index/working tree paths scanned: {len(roots)}")
    print(f"Credential-pattern matches: {found}")
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main())
