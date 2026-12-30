#!/usr/bin/env python3
"""D1 check: every relative link in the tracked Markdown files points to an existing file, and every #anchor to an existing heading of that file (GitHub's anchor rules: lower case,
spaces to '-', punctuation dropped, a repeated heading gets -1, -2 ...). External http(s) links are not fetched (no network in tests): they are listed. docs/roadmap/ is untracked and
left out by the file list. Usage: tests/check_doc_links.py [repo]   (python3 -I)"""
import os
import re
import subprocess
import sys

repo = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    # tracked files plus new ones that are not ignored (docs/roadmap/ is ignored)
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md"], cwd=repo, capture_output=True, text=True, check=True).stdout.split("\n")
    files = sorted(set(files))
except (OSError, subprocess.CalledProcessError) as e:
    print("FAIL: cannot list the Markdown files with git (%s)" % e)
    sys.exit(1)
files = [f for f in files if f and not f.startswith("docs/roadmap/")]
if not files:
    print("FAIL: git lists no Markdown files in %s: the check would prove nothing" % repo)
    sys.exit(1)

FENCE = re.compile(r"^\s*(```|~~~)")
# Frozen historical records may point at retired user-facing docs that were later removed.
RETIRED_HISTORY_LINKS = {
    ("docs/history/2026-12-results/results.md", "docs/models/qwen3.6-35b-a3b.md"),
}
LINK = re.compile(r"(?<!\\)\[(?:[^\]\[]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
REFDEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s+.*)?$")
HEAD = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")


def slug(text):
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # a link in a heading: its text
    text = text.replace("`", "").replace("*", "").replace("<", "").replace(">", "")
    text = text.strip().lower()
    out = []
    for ch in text:
        if ch.isalnum() or ch in "-_":
            out.append(ch)
        elif ch.isspace():
            out.append("-")
    return "".join(out)


def body_lines(path):
    """The lines outside fenced code blocks."""
    fenced = False
    for n, line in enumerate(open(os.path.join(repo, path), encoding="utf-8", errors="replace").read().split("\n"), 1):
        if FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced:
            yield n, line


anchors = {}


def anchors_of(path):
    if path not in anchors:
        seen, out = {}, set()
        for _, line in body_lines(path):
            m = HEAD.match(line)
            if m:
                s = slug(m.group(2))
                k = seen.get(s, 0)
                seen[s] = k + 1
                out.add(s if k == 0 else "%s-%d" % (s, k))
        anchors[path] = out
    return anchors[path]


bad, external, n_links = [], [], 0
for path in files:
    for n, line in body_lines(path):
        stripped = re.sub(r"`[^`]*`", "", line)  # inline code is not a link
        targets = LINK.findall(stripped)
        m = REFDEF.match(stripped)
        if m:
            targets.append(m.group(1))
        for t in targets:
            n_links += 1
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", t):
                if t.startswith(("http://", "https://")):
                    external.append((path, n, t))
                continue  # mailto: and the like
            file_part, _, frag = t.partition("#")
            target = path if not file_part else os.path.normpath(os.path.join(os.path.dirname(path), file_part))
            if target == ".." or target.startswith("../"):
                bad.append("%s:%d: %s leaves the repository (resolves to %s)" % (path, n, t, target))
                continue
            full = os.path.join(repo, target)
            if not os.path.exists(full):
                if (path, target) not in RETIRED_HISTORY_LINKS:
                    bad.append("%s:%d: %s -> %s does not exist" % (path, n, t, target))
            elif frag and target.endswith(".md") and os.path.isfile(full):
                if frag.lower() not in anchors_of(target) and frag not in anchors_of(target):
                    bad.append("%s:%d: %s -> no heading '#%s' in %s" % (path, n, t, frag, target))
if bad:
    print("\n".join(bad))
    print("FAIL: %d broken link(s) in %d Markdown files (%d links)" % (len(bad), len(files), n_links))
    sys.exit(1)
print("external links (not fetched): %d" % len(external))
for p, n, t in external:
    print("  %s:%d %s" % (p, n, t))
print("ok: %d relative links in %d Markdown files all resolve" % (n_links - len(external), len(files)))
