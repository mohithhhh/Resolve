"""Load help-center articles and split them into chunks for retrieval."""

from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

HELP_DIR = Path(__file__).resolve().parents[3] / "data" / "help"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 120


@dataclass(frozen=True)
class Article:
    source: str  # e.g. "billing/refund-policy"
    title: str
    category: str
    body: str


@dataclass(frozen=True)
class Chunk:
    id: str  # e.g. "billing/refund-policy#2"
    source: str
    title: str
    category: str
    section: str
    content: str

    @property
    def text_for_embedding(self) -> str:
        """Content prefixed with its title and section, so each chunk keeps its context."""
        heading = f"{self.title} > {self.section}" if self.section else self.title
        return f"{heading}\n\n{self.content}"


def _parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    if not raw.startswith("---\n"):
        return {}, raw
    header, _, body = raw[4:].partition("\n---\n")
    meta = {}
    for line in header.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip()
    return meta, body


def load_articles(root: Path = HELP_DIR) -> list[Article]:
    articles = []
    for path in sorted(root.rglob("*.md")):
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        source = path.relative_to(root).with_suffix("").as_posix()
        articles.append(
            Article(
                source=source,
                title=meta.get("title", path.stem.replace("-", " ").capitalize()),
                category=meta.get("category", path.parent.name),
                body=body.strip(),
            )
        )
    return articles


_header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "section")],
    strip_headers=True,
)
_size_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)


def split_article(article: Article) -> list[Chunk]:
    """Split by `##` section first, then by size if a section is long."""
    chunks: list[Chunk] = []
    for section_doc in _header_splitter.split_text(article.body):
        section = section_doc.metadata.get("section", "")
        for piece in _size_splitter.split_text(section_doc.page_content):
            if piece.strip():
                chunks.append(
                    Chunk(
                        id=f"{article.source}#{len(chunks)}",
                        source=article.source,
                        title=article.title,
                        category=article.category,
                        section=section,
                        content=piece.strip(),
                    )
                )
    return chunks


def load_chunks(root: Path = HELP_DIR) -> list[Chunk]:
    return [chunk for article in load_articles(root) for chunk in split_article(article)]
