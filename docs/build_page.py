"""Inject showcase_data.json into page_template.html -> index.html (one self-contained file)."""
from pathlib import Path
here = Path(__file__).parent
data = (here / "showcase_data.json").read_text().replace("</", "<\\/")
(here / "index.html").write_text((here / "page_template.html").read_text().replace("/*DATA*/", data))
print("wrote", here / "index.html")
