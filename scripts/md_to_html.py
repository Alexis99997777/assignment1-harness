#!/usr/bin/env python3
"""
简单 MD → HTML 转换器（0 依赖）。
用法: uv run python scripts/md_to_html.py design_memo.md > design_memo.html
然后 Chrome 打开 → Print → Save as PDF
"""

from __future__ import annotations

import re
import sys


def convert_inline(line: str) -> str:
    """简单的行内 markdown 转换：bold, italic, code, links."""
    # inline code `xxx`
    line = re.sub(r"`([^`]+)`", r"<code>\1</code>", line)
    # bold **xxx**
    line = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", line)
    # italic *xxx*
    line = re.sub(r"(?<![a-zA-Z0-9*])\*([^*]+)\*(?![a-zA-Z0-9*])", r"<em>\1</em>", line)
    return line


def md_to_html(md: str) -> str:
    out = []
    in_code = False
    in_list = False
    in_para = []

    def flush_para():
        if in_para:
            text = " ".join(in_para).strip()
            if text:
                out.append(f"<p>{convert_inline(text)}</p>")
            in_para.clear()

    def flush_list(current):
        if current[0]:
            out.append("</ul>")
            current[0] = False

    in_list_wrap = [False]

    for raw_line in md.splitlines():
        line = raw_line

        # fenced code block
        if line.startswith("```"):
            flush_para()
            flush_list(in_list_wrap)
            if in_code:
                out.append("</pre>")
                in_code = False
            else:
                out.append('<pre class="code">')
                in_code = True
            continue

        if in_code:
            out.append(html_escape(line))
            continue

        # heading
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m:
            flush_para()
            flush_list(in_list_wrap)
            level = len(m.group(1))
            out.append(f"<h{level}>{convert_inline(m.group(2).strip())}</h{level}>")
            continue

        # horizontal rule
        if re.match(r"^-{3,}$", line):
            flush_para()
            flush_list(in_list_wrap)
            out.append("<hr>")
            continue

        # list item
        m = re.match(r"^\s*[-*]\s+(.+)$", line)
        if m:
            flush_para()
            if not in_list_wrap[0]:
                out.append("<ul>")
                in_list_wrap[0] = True
            out.append(f"<li>{convert_inline(m.group(1))}</li>")
            continue

        # ordered list item
        m = re.match(r"^\s*\d+\.\s+(.+)$", line)
        if m:
            flush_para()
            if not in_list_wrap[0]:
                out.append("<ol>")
                in_list_wrap[0] = "ol"  # type: ignore
            out.append(f"<li>{convert_inline(m.group(1))}</li>")
            continue

        # blank line = paragraph break
        if not line.strip():
            flush_para()
            flush_list(in_list_wrap)
            continue

        # otherwise: add to current paragraph
        flush_list(in_list_wrap)
        in_para.append(line.strip())

    flush_para()
    flush_list(in_list_wrap)

    return "\n".join(out)


def html_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


TEMPLATE = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  @page {{ margin: 0.75in; }}
  body {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 11pt;
    line-height: 1.4;
    color: #000;
    max-width: 7.0in;
    margin: 0 auto;
  }}
  h1 {{ font-size: 16pt; margin: 0 0 0.3em 0; }}
  h2 {{ font-size: 13pt; margin: 1.2em 0 0.3em 0; border-bottom: 1px solid #999; padding-bottom: 2px; }}
  h3 {{ font-size: 11.5pt; margin: 0.9em 0 0.2em 0; font-weight: bold; }}
  p  {{ margin: 0.4em 0; text-align: justify; }}
  ul, ol {{ margin: 0.3em 0; padding-left: 1.5em; }}
  li {{ margin: 0.15em 0; }}
  code {{ font-family: Menlo, Consolas, monospace; font-size: 9.5pt; background: #f0f0f0; padding: 0 2px; }}
  pre.code {{
    font-family: Menlo, Consolas, monospace;
    font-size: 9.5pt;
    background: #f0f0f0;
    padding: 6px 10px;
    margin: 0.5em 0;
    border-left: 2px solid #999;
    white-space: pre-wrap;
  }}
  hr {{ border: none; border-top: 1px solid #ccc; margin: 1em 0; }}
  strong {{ font-weight: bold; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""


def main():
    if len(sys.argv) != 2:
        print("Usage: md_to_html.py <input.md>", file=sys.stderr)
        sys.exit(1)
    md = open(sys.argv[1], encoding="utf-8").read()
    body = md_to_html(md)
    title = sys.argv[1].rsplit("/", 1)[-1].rsplit(".", 1)[0]
    print(TEMPLATE.format(title=title, body=body))


if __name__ == "__main__":
    main()
