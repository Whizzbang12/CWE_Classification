"""Read the official MITRE CWE list (XML) and answer questions about one CWE id.

Release used: CWE 4.20 (2026-04-30), https://cwe.mitre.org/data/xml/cwec_v4.20.xml.zip. The newer release 5.0 (2026-10-28) appeared one month before this analysis and renames 'categories' to 'groupings'. We use 4.20, which still has the category element, and compare the parent mapping with 5.0. CWE is a trademark of The MITRE Corporation; the content is used under the CWE terms of use, with attribution.
"""

import hashlib
import io
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

VERSION = "4.20"
URL = f"https://cwe.mitre.org/data/xml/cwec_v{VERSION}.xml.zip"
RESEARCH_VIEW, SIMPLIFIED_VIEW = "1000", "1003"


def fetch(folder):
    """Download the release once. Returns the path of the XML file and the SHA-256 of the zip file."""
    folder.mkdir(parents=True, exist_ok=True)
    archive, xml = folder / f"cwec_v{VERSION}.xml.zip", folder / f"cwec_v{VERSION}.xml"
    if not archive.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            archive.write_bytes(response.read())
    if not xml.exists():
        zipfile.ZipFile(io.BytesIO(archive.read_bytes())).extractall(folder)
    return xml, hashlib.sha256(archive.read_bytes()).hexdigest()


class Taxonomy:
    def __init__(self, xml_path):
        root = ET.parse(xml_path).getroot()
        self.attributes = {key: root.get(key) for key in ("Name", "Version", "Date")}
        ns = {"c": root.tag.split("}")[0][1:]}
        self.entries = {}
        for kind, path in [("weakness", ".//c:Weaknesses/c:Weakness"), ("category", ".//c:Categories/c:Category"), ("view", ".//c:Views/c:View")]:
            for node in root.findall(path, ns):
                usage = node.find("c:Mapping_Notes/c:Usage", ns)
                parents = {}
                for rel in node.findall("c:Related_Weaknesses/c:Related_Weakness", ns):
                    if rel.get("Nature") == "ChildOf":
                        parents.setdefault(rel.get("View_ID"), []).append((rel.get("CWE_ID"), rel.get("Ordinal")))
                self.entries[node.get("ID")] = {"kind": kind, "name": node.get("Name"), "abstraction": node.get("Abstraction") or kind.title(), "status": node.get("Status"), "usage": usage.text if usage is not None else "", "parents": parents, "members": [m.get("CWE_ID") for m in node.findall(".//c:Has_Member", ns)]}

    def info(self, cwe):
        return self.entries.get(cwe.removeprefix("CWE-"))

    def primary_parent(self, number, view=RESEARCH_VIEW):
        parents = self.entries[number]["parents"].get(view, [])
        primary = [p for p, ordinal in parents if ordinal == "Primary"]
        if primary:
            return primary[0]
        return parents[0][0] if len(parents) == 1 else None

    def pillar(self, cwe):
        """Follow the primary parent in view 1000 up to a pillar (the top level). Returns (pillar id or None, reason, number of parents of the label)."""
        number = cwe.removeprefix("CWE-")
        entry = self.entries.get(number)
        if entry is None:
            return None, "not in the CWE list", 0
        if entry["kind"] != "weakness":
            return None, f"{entry['kind']}, not a weakness", 0
        if entry["status"] == "Deprecated":
            return None, "deprecated", 0
        n_parents = len({p for p, _ in entry["parents"].get(RESEARCH_VIEW, [])})
        seen = set()
        while self.entries[number]["abstraction"] != "Pillar":
            seen.add(number)
            number = self.primary_parent(number)
            if number is None or number in seen or number not in self.entries:
                return None, "no primary parent chain", n_parents
        return f"CWE-{number}", "mapped", n_parents

    def simplified_parent(self, cwe):
        """The entry of view 1003 (the list that vulnerability databases use) that stands for this label."""
        number = cwe.removeprefix("CWE-")
        top = set(self.entries[SIMPLIFIED_VIEW]["members"])
        if number in top:
            return f"CWE-{number}", "is a top entry of view 1003"
        entry = self.entries.get(number)
        if entry is None or entry["kind"] != "weakness":
            return None, "not a weakness"
        parents = [p for p, _ in entry["parents"].get(SIMPLIFIED_VIEW, [])]
        if len(parents) == 1:
            return f"CWE-{parents[0]}", "child in view 1003"
        if parents:
            primary = self.primary_parent(number, SIMPLIFIED_VIEW)
            return (f"CWE-{primary}", "several parents, primary used") if primary else (None, "several parents, none primary")
        return None, "not in view 1003"

    def ancestors(self, cwe):
        """All parents of all levels in view 1000."""
        number = cwe.removeprefix("CWE-")
        found, todo = set(), [number]
        while todo:
            entry = self.entries.get(todo.pop())
            for parent, _ in (entry["parents"].get(RESEARCH_VIEW, []) if entry else []):
                if parent not in found:
                    found.add(parent)
                    todo.append(parent)
        return {f"CWE-{n}" for n in found}

    def is_broad(self, cwe):
        """Broad or discouraged label: a category, a pillar, or an entry whose official mapping note says 'Discouraged' or 'Prohibited'."""
        entry = self.info(cwe)
        return bool(entry) and (entry["kind"] != "weakness" or entry["abstraction"] == "Pillar" or entry["usage"] in ("Discouraged", "Prohibited"))
