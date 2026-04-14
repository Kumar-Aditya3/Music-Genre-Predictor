"""
Build an EPUB book from the project manuscript in docs/book/.
"""

from __future__ import annotations

from pathlib import Path

import markdown
from ebooklib import epub


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "docs" / "book" / "music_genre_classifier_book.md"
OUT_DIR = ROOT / "outputs" / "books"
OUT_PATH = OUT_DIR / "Music_Genre_Classification_End_to_End.epub"


def split_chapters(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, list[str]]] = []
    current_title = "Front Matter"
    current_lines: list[str] = []

    for line in text.splitlines():
        if line.startswith("# Chapter "):
            if current_lines:
                sections.append((current_title, current_lines))
            current_title = line[2:].strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_lines))

    return [(title, "\n".join(lines).strip()) for title, lines in sections]


def build() -> Path:
    text = SOURCE.read_text(encoding="utf-8")
    chapters = split_chapters(text)

    book = epub.EpubBook()
    book.set_identifier("music-genre-classification-end-to-end")
    book.set_title("Music Genre Classification End to End")
    book.set_language("en")
    book.add_author("Codex for Kumar Aditya")

    style = epub.EpubItem(
        uid="style",
        file_name="style.css",
        media_type="text/css",
        content="""
body { font-family: Georgia, serif; line-height: 1.5; }
h1, h2, h3 { font-family: Arial, sans-serif; }
pre, code { font-family: Consolas, monospace; }
blockquote { color: #444; border-left: 3px solid #999; padding-left: 1em; }
""",
    )
    book.add_item(style)

    epub_chapters = []
    for idx, (title, body_md) in enumerate(chapters, start=1):
        body_html = markdown.markdown(
            body_md,
            extensions=["fenced_code", "tables", "toc", "sane_lists"],
        )
        chapter = epub.EpubHtml(
            title=title,
            file_name=f"chapter_{idx:02d}.xhtml",
            lang="en",
        )
        chapter.content = f"<h1>{title}</h1>\n{body_html}"
        book.add_item(chapter)
        epub_chapters.append(chapter)

    book.toc = tuple(epub_chapters)
    book.spine = ["nav", *epub_chapters]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    epub.write_epub(str(OUT_PATH), book, {})
    return OUT_PATH


if __name__ == "__main__":
    path = build()
    print(path)
