"""Read the policy files and cut them into one chunk per numbered section."""
import re
from dataclasses import dataclass
from pathlib import Path

# The "policies" folder, found relative to this file so it works from anywhere.
POLICY_DIR = Path(__file__).resolve().parent.parent / "policies"

# Matches a heading such as "## 4. Accommodation": group 1 = "4", group 2 = "Accommodation".
SECTION_HEADING = re.compile(r"^##\s+(\d+)\.\s*(.*)$")


@dataclass(frozen=True)
class Chunk:
    """One section of one policy."""

    chunk_id: str       # e.g. "04_business_travel_policy#4"
    doc_id: str         # file name without .md
    section: str        # section number as text, e.g. "4"
    policy_title: str   # e.g. "Business Travel Policy"
    section_title: str  # e.g. "Accommodation"
    lines: tuple        # the text lines of the section, copied from the file

    @property
    def search_text(self) -> str:
        """The text we search in: both titles plus the section's lines."""
        return f"{self.policy_title} - {self.section_title}\n" + "\n".join(self.lines)


def parse_policy(path: Path) -> list[Chunk]:
    """Cut one policy file into chunks."""
    policy_title = path.stem
    sections = []  # each item: (number, title, list of lines)

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        heading = SECTION_HEADING.match(line)
        if heading:
            # A numbered heading starts a new section.
            sections.append((heading.group(1), heading.group(2), []))
        elif line.startswith("# "):
            policy_title = line.removeprefix("# ")
        elif sections and line:
            # Add the line to the current section, without its bullet dash.
            sections[-1][2].append(line.removeprefix("- "))

    return [
        Chunk(
            chunk_id=f"{path.stem}#{number}",
            doc_id=path.stem,
            section=number,
            policy_title=policy_title,
            section_title=title,
            lines=tuple(lines),
        )
        for number, title, lines in sections
    ]


def load_chunks(policy_dir: Path = POLICY_DIR) -> list[Chunk]:
    """Read every .md file in the policy folder."""
    chunks = []
    for path in sorted(policy_dir.glob("*.md")):
        chunks.extend(parse_policy(path))
    if not chunks:
        raise RuntimeError(f"No policy sections found in {policy_dir}")
    return chunks


if __name__ == "__main__":
    # This part runs only when we test this file directly.
    all_chunks = load_chunks()
    print("Files:", len({chunk.doc_id for chunk in all_chunks}))
    print("Chunks:", len(all_chunks))
    example = next(c for c in all_chunks if c.chunk_id == "04_business_travel_policy#4")
    print("---", example.chunk_id, "---")
    print(example.search_text)