import sys, pathlib, markdown

src = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
body = markdown.markdown(src.read_text(encoding="utf-8"),
                         extensions=["tables", "fenced_code", "toc", "sane_lists"])
css = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: 'Segoe UI', Calibri, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 14.5pt; margin-top: 22px; border-bottom: 1px solid #bbb; padding-bottom: 2px; page-break-after: avoid; }
h3 { font-size: 12pt; margin-top: 16px; page-break-after: avoid; }
html, body { background: #ffffff; } * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
table { border-collapse: collapse; margin: 8px 0 12px; font-size: 9pt; } thead { display: table-header-group; } tr { page-break-inside: avoid; }
td { background: #ffffff; }
th, td { border: 1px solid #c8c8c8; padding: 3px 6px; vertical-align: top; text-align: left; }
th { background: #eef0f3; }
tr:nth-child(even) td { background: #f7f8fa; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f2f2f2; padding: 0 2px; }
pre { background: #f5f5f5; border: 1px solid #ddd; padding: 8px; font-size: 8.5pt; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 100%; }
blockquote { border-left: 3px solid #bbb; margin-left: 0; padding-left: 10px; color: #444; }
"""
out.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Technical Report</title>"
               f"<base href='{src.parent.resolve().as_uri()}/'><style>{css}</style></head><body>{body}</body></html>",
               encoding="utf-8")
print("ok", out)
