"""Rebuild the index in README.md from the yearly pages in models/.

Run it after adding or changing an entry:

    python scripts-and-raw-data/build-index.py

The pages models/<year>.md are the source and are edited by hand. This script adds an
invisible anchor above any entry that lacks one, so that the index can link to it, and
rewrites the part of README.md between the "index:start" and "index:end" comments.
It stops without changing anything if an entry cannot be read.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- index:start -->", "<!-- index:end -->"
ANCHOR = re.compile(r'<a name="([^"]+)"></a>')
BULLET = re.compile(r"- \[(.+?)\]\((\S+)\)\s*$")


def slug(text):
    """Turn a heading into an anchor in the same way as GitHub does."""
    return re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")


def cell(text):
    return text.strip().replace("|", "\\|")


def read_page(path):
    """Return the page's lines, with missing anchors added, and its entries."""
    lines = path.read_text(encoding="utf-8").split("\n")
    used = {slug(line[5:]) for line in lines if line.startswith("#### ")}
    used |= {m[1] for m in map(ANCHOR.fullmatch, lines) if m}
    out, entries, problems = [], [], []
    org, anchor, entry = None, None, None

    for number, line in enumerate(lines, 1):
        where = f"{path.name}:{number}"
        if line.startswith("#### "):
            org = line[5:].strip()
        elif ANCHOR.fullmatch(line):
            anchor = ANCHOR.fullmatch(line)[1]
        elif line.startswith("- "):
            match = BULLET.match(line)
            if not match or not org:
                problems.append(f"{where}: expected '- [Model](link)' under a '#### Organization' heading")
            else:
                if anchor is None:
                    base = anchor = slug(match[1])
                    count = 1
                    while anchor in used:
                        count += 1
                        anchor = f"{base}-{count}"
                    used.add(anchor)
                    out += [f'<a name="{anchor}"></a>', ""]
                entry = {"name": match[1], "link": match[2], "org": org, "page": path.name,
                         "anchor": anchor, "where": where}
                entries.append(entry)
            anchor = None
        elif entry and re.match(r"  [^\s:`][^:]*: ", line):
            key, value = line.strip().split(": ", 1)
            entry.setdefault(key, value)
        out.append(line)

    for entry in entries:
        date = entry.get("date created", "")
        if not re.fullmatch(r"\d{4}-\d\d-\d\d", date):
            problems.append(f"{entry['where']}: {entry['name']} needs 'date created: YYYY-MM-DD'")
        elif date[:4] != path.stem:
            problems.append(f"{entry['where']}: {entry['name']} is dated {date} but is on the {path.stem} page")
    return "\n".join(out), entries, problems


def entry_link(entry):
    return f"[{cell(entry['name'])}](models/{entry['page']}#{entry['anchor']})"


def build_index(entries):
    years = sorted({e["date created"][:4] for e in entries}, reverse=True)
    out = ["## Models by Year", "",
           f"{len(entries)} models, newest first. Each name links to the full structured description.", ""]
    for year in years:
        rows = [e for e in entries if e["date created"][:4] == year]
        rows.sort(key=lambda e: e["date created"], reverse=True)
        out += [f"### {year}", "", f"Full descriptions: [models/{year}.md](models/{year}.md)", "",
                "| Model | Organization | Date | Parameters | License | Source |",
                "|---|---|---|---|---|---|"]
        for e in rows:
            out.append(f"| {entry_link(e)} | {cell(e['org'])} | {e['date created']} "
                       f"| {cell(e.get('number of parameters', ''))} | {cell(e.get('license', ''))} "
                       f"| [link]({e['link']}) |")
        out.append("")

    orgs = {}
    for e in sorted(entries, key=lambda e: e["date created"]):
        orgs.setdefault(e["org"], []).append(e)
    out += ["## Organizations", "", "Ordered by each organization's earliest model in the list.", ""]
    for org, models in orgs.items():
        out.append(f'- <a name="{slug(org)}"></a>**{org}**: ' + ", ".join(map(entry_link, models)))
    return "\n".join(out)


def main():
    pages, entries, problems = {}, [], []
    for path in sorted((ROOT / "models").glob("[0-9][0-9][0-9][0-9].md")):
        pages[path], found, wrong = read_page(path)
        entries += found
        problems += wrong

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if text.count(START) != 1 or text.count(END) != 1:
        problems.append(f"README.md must contain '{START}' and '{END}' once each")
    if not entries:
        problems.append("no entries found in models/")
    if problems:
        sys.exit("Nothing was changed:\n" + "\n".join(problems))

    before, rest = text.split(START)
    after = rest.split(END)[1]
    pages[readme] = f"{before}{START}\n\n{build_index(entries)}\n\n{END}{after}"
    for path, new in pages.items():
        if new != path.read_text(encoding="utf-8"):
            path.write_text(new, encoding="utf-8", newline="\n")
            print("updated", path.relative_to(ROOT).as_posix())
    print(f"{len(entries)} models indexed")


if __name__ == "__main__":
    main()
