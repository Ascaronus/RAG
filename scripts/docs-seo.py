"""Apply documentation metadata after Jekyll and extend the landing page sitemap."""
import html
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET

root = Path("_site")
origin = "https://ragengine.dev/"
metadata = json.loads(Path(__file__).with_suffix(".json").read_text())
namespace = "http://www.sitemaps.org/schemas/sitemap/0.9"
ET.register_namespace("", namespace)
sitemap = ET.parse(root / "sitemap.xml")
for route, (title, description) in metadata.items():
    path = root / route
    head, body = path.read_text().split("</head>", 1)
    canonical = origin + route
    head = re.sub(r"<title>.*?</title>|<script type=\"application/ld\+json\">.*?</script>",
                  "", head, flags=re.S)
    head = re.sub(r'<(?:meta|link)\s+[^>]*(?:name|property|rel)="(?:description|canonical|og:title|og:description|og:url|twitter:title|twitter:description)"[^>]*>', "", head)
    head = re.sub(r'<html lang="[^"]+"', '<html lang="ru"', head)
    title, description = html.escape(title), html.escape(description)
    head += f"""<title>{title}</title>
<meta name="description" content="{description}">
<link rel="canonical" href="{canonical}">
<meta property="og:url" content="{canonical}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{description}">
<meta name="twitter:title" content="{title}">
<meta name="twitter:description" content="{description}">
"""
    assert head.count('rel="canonical"') == head.count('name="description"') == head.count("<title>") == 1, route
    path.write_text(head + "</head>" + body)
    entry = ET.SubElement(sitemap.getroot(), f"{{{namespace}}}url")
    ET.SubElement(entry, f"{{{namespace}}}loc").text = canonical

urls = [node.text for node in sitemap.iter(f"{{{namespace}}}loc")]
assert len(set(urls)) == len(urls) == 15 + len(metadata)
for url in urls:
    assert url.startswith(origin)
    assert (root / url[len(origin):] / "index.html" if url.endswith("/") else root / url[len(origin):]).is_file(), url
ET.indent(sitemap)
sitemap.write(root / "sitemap.xml", encoding="utf-8", xml_declaration=True)
print(f"Verified {len(urls)} sitemap URLs")
