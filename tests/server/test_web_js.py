#!/usr/bin/env python3
"""Syntax and unit checks for the embedded web console JS (src/server/web/).

Skips with exit code 77 if node is not installed.
Usage: test_web_js.py <src/server/web dir>
"""
import os
import re
import shutil
import subprocess
import sys

MD_TESTS = r"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

const mdPath = process.argv[1];
const src = fs.readFileSync(mdPath, "utf8");
const ctx = { globalThis: {} };
ctx.globalThis = ctx;
vm.runInNewContext(src, ctx, { filename: mdPath });

const MD = ctx.SluiceMD;
assert.ok(MD && typeof MD.render === "function", "SluiceMD.render exported");

// Empty and nullish inputs
assert.strictEqual(MD.render(null), "");
assert.strictEqual(MD.render(undefined), "");
assert.strictEqual(MD.render(""), "");

// Headings, paragraphs, line normalization, horizontal rules
assert.strictEqual(MD.render("# One\r\n## Two\r### Three\n#### Four"), "<h1>One</h1><h2>Two</h2><h3>Three</h3><h4>Four</h4>");
assert.strictEqual(MD.render("a\r\nb\n\nc"), "<p>a<br>b</p><p>c</p>");
assert.strictEqual(MD.render("---\n***"), "<hr><hr>");

// Inline formatting and code span protection
assert.strictEqual(
  MD.render("***bi*** **b** *i* _u_ `a_b *c*`"),
  '<p><strong><em>bi</em></strong> <strong>b</strong> <em>i</em> <em>u</em> <code class="md-inline">a_b *c*</code></p>'
);
assert.strictEqual(MD.render("snake_case_var stays plain"), "<p>snake_case_var stays plain</p>");

// Lists and blockquotes
assert.strictEqual(MD.render("- one\n* two"), "<ul><li>one</li><li>two</li></ul>");
assert.strictEqual(MD.render("1. first\n2. second"), "<ol><li>first</li><li>second</li></ol>");
assert.strictEqual(MD.render("> alpha\n> beta"), "<blockquote>alpha<br>beta</blockquote>");

// Fenced code blocks
assert.strictEqual(
  MD.render("```js\nconst x = 1 < 2;\n```"),
  '<div class="md-code-wrap"><div class="md-code-head"><span class="md-lang">js</span></div><pre class="md-code"><code>const x = 1 &lt; 2;</code></pre></div>'
);
assert.strictEqual(
  MD.render("```\nplain\n```"),
  '<div class="md-code-wrap"><pre class="md-code"><code>plain</code></pre></div>'
);

// Tables with alignment and missing trailing cell
const tbl = MD.render("| L | C | R | D |\n| :--- | :---: | ---: | --- |\n| a | b | c |\n| d | e | f | g |");
assert.ok(tbl.includes('<th style="text-align:left">L</th>'), tbl);
assert.ok(tbl.includes('<th style="text-align:center">C</th>'), tbl);
assert.ok(tbl.includes('<th style="text-align:right">R</th>'), tbl);
assert.ok(tbl.includes("<th>D</th>"), tbl);
assert.ok(tbl.includes("<td></td>"), "missing trailing cell padded: " + tbl);

// XSS escaping across every markdown context
const xssCases = [
  "<script>alert(1)</script>",
  "`<img src=x onerror=alert(1)>`",
  "```\"><script>alert(1)</script>\n<b>x</b>\n```",
  "# <svg onload=alert(1)>",
  "> <a href=\"javascript:alert(1)\">click</a>",
  "- <iframe src='x'></iframe>",
  "| <img src=x onerror=alert(1)> |\n| --- |\n| \"'&<> |",
];
for (const payload of xssCases) {
  const html = MD.render(payload);
  assert.ok(!/<script|<img|<svg|<iframe|<a\s|<b>/i.test(html), "unescaped HTML for " + JSON.stringify(payload) + ": " + html);
  assert.ok(html.includes("&lt;") || html.includes("&quot;") || html.includes("&#39;"), "expected escaping: " + html);
}
"""


def main():
    if len(sys.argv) != 2:
        sys.stderr.write("usage: test_web_js.py <src/server/web dir>\n")
        return 2
    web_dir = sys.argv[1]
    node = shutil.which("node")
    if not node:
        print("server_web_js: node not found: skipped")
        return 77

    app_js = os.path.join(web_dir, "app.js")
    md_js = os.path.join(web_dir, "md.js")
    index_html = os.path.join(web_dir, "index.html")

    for path in (md_js, app_js):
        res = subprocess.run([node, "--check", path], capture_output=True, text=True, timeout=30)
        if res.returncode != 0:
            sys.stderr.write("node --check failed for %s:\n%s%s\n" % (path, res.stdout, res.stderr))
            return 1
    print("ok   node --check md.js app.js")

    res = subprocess.run([node, "-e", MD_TESTS, md_js], capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        sys.stderr.write("md.js unit tests failed:\n%s%s\n" % (res.stdout, res.stderr))
        return 1
    print("ok   md.js render and XSS escaping")

    with open(index_html, "r", encoding="utf-8") as f:
        html = f.read()
    refs = re.findall(r'(?:src|href)="/web/([^"?#]+)"', html)
    assert "md.js" in refs and "app.js" in refs and "app.css" in refs, "missing core asset refs: %r" % refs
    for rel in refs:
        target = os.path.join(web_dir, rel)
        assert os.path.isfile(target), "index.html references missing asset: %s" % target
    print("ok   index.html /web/* asset references (%d)" % len(refs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
