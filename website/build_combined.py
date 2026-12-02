"""Build the one-page combined website from the two study pages.

    python website/build_combined.py

Reads website/ferry/index.html and website/sailboat/index.html (each built by its own
study's scripts), takes their interactive panels and their problem, methods and checks
sections, prefixes every element id (f- for the ferry, s- for the sailboat) so the two
copies of the same page structure do not collide, and writes website/index.html with a
shared introduction, both studies, and combined lessons, limits and reproduction steps.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY_SECTIONS = ["voyage", "trend", "problem", "methods", "checks"]


def split_page(path):
    page = (HERE / path).read_text(encoding="utf-8")
    css = page[page.index("<style>") + 7: page.index("</style>")]
    script = page[page.rindex("<script>") + 8: page.rindex("</script>")]
    body = page[page.index("<body"): page.rindex("<script>")]
    return css, body, script


def block(body, start, end):
    i = body.index(start)
    return body[i: body.index(end, i) + len(end)]


def explore_panel(body):
    """The hero's interactive results panel: from its opening tag to the end of the hero."""
    i = body.index('<div class="panel" id="explore">')
    j = body.index("</header>", i)
    inner = body[i:j].rstrip()
    assert inner.endswith("</div>"), "hero should close its .wrap after the panel"
    return inner[: -len("</div>")].rstrip()


def ids_in(html):
    return set(re.findall(r'\bid="([\w-]+)"', html))


def prefix_html(html, ids, p):
    def sub_attr(m):
        name, value = m.group(1), m.group(2)
        parts = [p + v if v in ids else v for v in value.split()]
        return f'{name}="{" ".join(parts)}"'
    html = re.sub(r'\b(id|for|aria-labelledby|aria-describedby|aria-controls)="([^"]+)"', sub_attr, html)
    html = re.sub(r'href="#([\w-]+)"', lambda m: f'href="#{p}{m.group(1)}"' if m.group(1) in ids else m.group(0), html)
    html = re.sub(r'data-copy="([\w-]+)"', lambda m: f'data-copy="{p}{m.group(1)}"' if m.group(1) in ids else m.group(0), html)
    return html


def prefix_js(js, ids, p, scope):
    names = sorted(ids, key=len, reverse=True)
    alt = "|".join(re.escape(n) for n in names)
    js = re.sub(rf"getElementById\((['\"])({alt})\1\)", lambda m: f"getElementById({m.group(1)}{p}{m.group(2)}{m.group(1)})", js)
    js = re.sub(rf"(querySelector(?:All)?\((['\"]))#({alt})(?=[\s'\"\.\[:>])", lambda m: f"{m.group(1)}#{p}{m.group(3)}", js)
    js = re.sub(rf'\bid="({alt})"', lambda m: f'id="{p}{m.group(1)}"', js)          # ids written into SVG markup
    js = re.sub(r"ship\('(sh-[\w-]+)'", lambda m: f"ship('{p}{m.group(1)}'", js)      # ship markers created by id
    js = js.replace("document.querySelectorAll('.seg button')", f"document.querySelectorAll('#{scope} .seg button')")
    js = js.replace("document.querySelectorAll('.copy')", f"document.querySelectorAll('#{scope} .copy')")
    return "(function(){\n" + js + "\n})();"


def prefix_css(css, ids, p):
    return re.sub(r"#([\w-]+)", lambda m: f"#{p}{m.group(1)}" if m.group(1) in ids else m.group(0), css)


def study(path, p, scope):
    css, body, js = split_page(path)
    parts = [explore_panel(body)] + [block(body, f'<section class="band', "</section>") for _ in []]
    sections = {}
    for name in STUDY_SECTIONS:
        start = re.search(rf'<section class="band[^"]*" id="{name}">', body).group(0)
        sections[name] = block(body, start, "</section>")
    html_all = parts[0] + "".join(sections.values())
    ids = ids_in(html_all) | {"rt-base", "rt-k", "rt-pf", "sh-base", "sh-k"}
    missing = [i for i in re.findall(r"getElementById\('([^']+)'\)", js) if i not in ids]
    assert not missing, f"{path}: script needs elements not copied: {missing}"
    fix = lambda h: prefix_html(h, ids, p)
    return {"css": css, "ids": ids, "explore": fix(parts[0]),
            "sections": {k: fix(v) for k, v in sections.items()},
            "js": prefix_js(js, ids, p, scope)}


def main():
    f = study("ferry/index.html", "f-", "ferry")
    s = study("sailboat/index.html", "s-", "sailboat")
    shell = (HERE / "combined_template.html").read_text(encoding="utf-8")
    # Sailboat CSS is a superset of the ferry CSS; scope its id rules, then add ferry-only id rules.
    css = prefix_css(s["css"], s["ids"], "s-")
    css += "\n" + "\n".join(prefix_css(r, f["ids"], "f-") for r in re.findall(r"[^{}\n]*#[\w-]+[^{}]*\{[^}]*\}", f["css"])
                             if any(f"#{i}" in r for i in f["ids"]))
    def study_html(x, label, title, intro):
        sec = x["sections"]
        return (f'<section class="band studyhead" id="{label}"><div class="wrap"><div class="kicker">{title}</div>{intro}'
                f'{x["explore"]}</div></section>\n' + sec["voyage"] + sec["trend"] + sec["problem"] + sec["methods"] + sec["checks"])
    page = (shell.replace("/*CSS*/", css)
            .replace("<!--FERRY-->", study_html(f, "ferry", "Study 1 · Ferry, planned in port",
                     shell.split("<!--FERRY_INTRO-->")[1].split("<!--/FERRY_INTRO-->")[0]))
            .replace("<!--SAILBOAT-->", study_html(s, "sailboat", "Study 2 · Sailboat, re-planning at every node",
                     shell.split("<!--SAIL_INTRO-->")[1].split("<!--/SAIL_INTRO-->")[0]))
            .replace("/*FERRY_JS*/", f["js"]).replace("/*SAIL_JS*/", s["js"]))
    page = re.sub(r"<!--FERRY_INTRO-->.*?<!--/FERRY_INTRO-->|<!--SAIL_INTRO-->.*?<!--/SAIL_INTRO-->", "", page, flags=re.S)
    dup = [i for i in set(re.findall(r'\bid="([\w-]+)"', page)) if page.count(f'id="{i}"') > 1 and not i.startswith("${")]
    assert not dup, f"duplicate ids: {dup}"
    (HERE / "index.html").write_text(page, encoding="utf-8")
    print("website/index.html", len(page) // 1024, "KB")


if __name__ == "__main__":
    main()
