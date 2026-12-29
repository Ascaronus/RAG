"""Apply documentation metadata after Jekyll and extend the landing page sitemap."""
import html
import json
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

root = Path("_site")
origin = "https://ragengine.dev/"
metadata = json.loads(Path(__file__).with_suffix(".json").read_text())
namespace = "http://www.sitemaps.org/schemas/sitemap/0.9"
ET.register_namespace("", namespace)
xhtml = "http://www.w3.org/1999/xhtml"
ET.register_namespace("xhtml", xhtml)
sitemap = ET.parse(root / "sitemap.xml")
# Verify the product sitemap before adding documentation.
landing_pages = sitemap.getroot().findall(f"{{{namespace}}}url")
landing_urls = {page.findtext(f"{{{namespace}}}loc") for page in landing_pages}
assert len(landing_urls) == len(landing_pages) == 15 and origin in landing_urls
for page in landing_pages:
    links = page.findall(f"{{{xhtml}}}link")
    assert all(link.get("rel") == "alternate" for link in links)
    variants = {link.attrib["hreflang"]: link.attrib["href"] for link in links}
    assert len(variants) == len(links) == len(landing_urls) + 1
    assert variants.pop("x-default") == origin
    assert set(variants.values()) == landing_urls
    assert all(href == (origin if lang == "en" else origin + lang + "/")
               for lang, href in variants.items())
assert f"Sitemap: {origin}sitemap.xml" in (root / "robots.txt").read_text().splitlines()

# The website owns the localized templates, search indexes and article SEO.
# Older website revisions still use the Jekyll metadata pass below.
renderer = Path("website-source/documentation/publish.sh")
if renderer.is_file():
    subprocess.run(["bash", str(renderer)], check=True)
    # Validate the actual publication artifact after the external renderer returns.
    rendered = ET.parse(root / "sitemap.xml").getroot()
    entries = rendered.findall(f"{{{namespace}}}url")
    published = {entry.findtext(f"{{{namespace}}}loc") for entry in entries}
    assert len(published) == len(entries) and landing_urls < published
    for url in published:
        assert url.startswith(origin), url
        relative = url.removeprefix(origin)
        assert ".." not in relative.split("/") and not relative.startswith("/"), url
        path = root / (relative + "index.html" if url.endswith("/") else relative)
        head = path.read_text(encoding="utf-8").split("</head>", 1)[0]
        assert f'<link rel="canonical" href="{url}">' in head, url
        assert 'name="robots" content="noindex' not in head, url
        if url not in landing_urls:
            assert '"TechArticle"' in head and '"BreadcrumbList"' in head, url
    print(f"Verified {len(published)} canonical pages in the final sitemap")
    raise SystemExit(0)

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
assert len(set(urls)) == len(urls) == len(landing_urls) + len(metadata)
for url in urls:
    assert url.startswith(origin)
    assert (root / url[len(origin):] / "index.html" if url.endswith("/") else root / url[len(origin):]).is_file(), url
ET.indent(sitemap)
sitemap.write(root / "sitemap.xml", encoding="utf-8", xml_declaration=True)
print(f"Verified {len(urls)} sitemap URLs")
