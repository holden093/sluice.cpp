(function (root) {
  "use strict";

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInline(escaped) {
    var codeSlots = [];
    var text = escaped.replace(/`([^`\n]+)`/g, function (_, code) {
      var idx = codeSlots.length;
      codeSlots.push('<code class="md-inline">' + code + "</code>");
      return "\x00C" + idx + "\x00";
    });

    text = text.replace(/\*\*\*([^*\n]+)\*\*\*/g, "<strong><em>$1</em></strong>");
    text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    text = text.replace(/(^|[^a-zA-Z0-9_])_([^_\n]+)_(?![a-zA-Z0-9_])/g, "$1<em>$2</em>");

    text = text.replace(/\x00C(\d+)\x00/g, function (_, idx) {
      return codeSlots[Number(idx)];
    });
    return text;
  }

  function splitTableRow(line) {
    var s = line.trim();
    if (s.charAt(0) === "|") s = s.slice(1);
    if (s.charAt(s.length - 1) === "|") s = s.slice(0, -1);
    return s.split("|").map(function (c) {
      return c.trim();
    });
  }

  function parseTableAlign(line) {
    if (line.indexOf("|") === -1) return null;
    var cells = splitTableRow(line);
    if (!cells.length) return null;
    var aligns = [];
    for (var i = 0; i < cells.length; i++) {
      var c = cells[i];
      if (!/^:?-{3,}:?$/.test(c)) return null;
      var left = c.charAt(0) === ":";
      var right = c.charAt(c.length - 1) === ":";
      if (left && right) aligns.push("center");
      else if (right) aligns.push("right");
      else if (left) aligns.push("left");
      else aligns.push("");
    }
    return aligns;
  }

  function renderCodeBlock(lang, lines) {
    var cleanLang = lang.trim();
    var badge = cleanLang
      ? '<div class="md-code-head"><span class="md-lang">' + cleanLang + "</span></div>"
      : "";
    return (
      '<div class="md-code-wrap">' +
      badge +
      '<pre class="md-code"><code>' +
      lines.join("\n") +
      "</code></pre></div>"
    );
  }

  function render(input) {
    if (input === null || input === undefined) return "";
    var escaped = escapeHtml(input).replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    var lines = escaped.split("\n");
    var out = [];
    var i = 0;

    while (i < lines.length) {
      var line = lines[i];

      var fence = /^```([^\s`]*)\s*$/.exec(line);
      if (fence) {
        var lang = fence[1] || "";
        var codeLines = [];
        i++;
        while (i < lines.length && !/^```\s*$/.test(lines[i])) {
          codeLines.push(lines[i]);
          i++;
        }
        if (i < lines.length) i++;
        out.push(renderCodeBlock(lang, codeLines));
        continue;
      }

      if (/^\s*$/.test(line)) {
        i++;
        continue;
      }

      var heading = /^(#{1,4})\s+(.+)$/.exec(line);
      if (heading) {
        var lvl = heading[1].length;
        out.push("<h" + lvl + ">" + formatInline(heading[2].trim()) + "</h" + lvl + ">");
        i++;
        continue;
      }

      if (/^\s*(?:-{3,}|\*{3,})\s*$/.test(line)) {
        out.push("<hr>");
        i++;
        continue;
      }

      if (i + 1 < lines.length && line.indexOf("|") !== -1) {
        var aligns = parseTableAlign(lines[i + 1]);
        if (aligns) {
          var headers = splitTableRow(line);
          var thead = "<thead><tr>";
          for (var h = 0; h < headers.length; h++) {
            var ha = aligns[h] ? ' style="text-align:' + aligns[h] + '"' : "";
            thead += "<th" + ha + ">" + formatInline(headers[h]) + "</th>";
          }
          thead += "</tr></thead>";
          i += 2;
          var tbody = "<tbody>";
          while (i < lines.length && lines[i].indexOf("|") !== -1 && !/^\s*$/.test(lines[i])) {
            var row = splitTableRow(lines[i]);
            tbody += "<tr>";
            for (var c = 0; c < headers.length; c++) {
              var ca = aligns[c] ? ' style="text-align:' + aligns[c] + '"' : "";
              tbody += "<td" + ca + ">" + formatInline(row[c] || "") + "</td>";
            }
            tbody += "</tr>";
            i++;
          }
          tbody += "</tbody>";
          out.push('<div class="md-table-wrap"><table class="md-table">' + thead + tbody + "</table></div>");
          continue;
        }
      }

      if (/^&gt;\s?/.test(line)) {
        var quoteLines = [];
        while (i < lines.length && /^&gt;\s?/.test(lines[i])) {
          quoteLines.push(formatInline(lines[i].replace(/^&gt;\s?/, "")));
          i++;
        }
        out.push("<blockquote>" + quoteLines.join("<br>") + "</blockquote>");
        continue;
      }

      if (/^\s*[-*]\s+/.test(line)) {
        var ul = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          ul.push("<li>" + formatInline(lines[i].replace(/^\s*[-*]\s+/, "")) + "</li>");
          i++;
        }
        out.push("<ul>" + ul.join("") + "</ul>");
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        var ol = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          ol.push("<li>" + formatInline(lines[i].replace(/^\s*\d+\.\s+/, "")) + "</li>");
          i++;
        }
        out.push("<ol>" + ol.join("") + "</ol>");
        continue;
      }

      var para = [];
      while (
        i < lines.length &&
        !/^\s*$/.test(lines[i]) &&
        !/^```/.test(lines[i]) &&
        !/^(#{1,4})\s+/.test(lines[i]) &&
        !/^\s*(?:-{3,}|\*{3,})\s*$/.test(lines[i]) &&
        !/^&gt;\s?/.test(lines[i]) &&
        !/^\s*[-*]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i])
      ) {
        if (i + 1 < lines.length && lines[i].indexOf("|") !== -1 && parseTableAlign(lines[i + 1])) {
          break;
        }
        para.push(formatInline(lines[i]));
        i++;
      }
      if (para.length) {
        out.push("<p>" + para.join("<br>") + "</p>");
      }
    }

    return out.join("");
  }

  root.SluiceMD = { render: render };
})(globalThis);
