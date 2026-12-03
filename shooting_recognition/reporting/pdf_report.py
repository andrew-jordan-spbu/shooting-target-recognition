from pathlib import Path
from typing import Optional

from fpdf import FPDF

from config.settings import OUTPUT_FOLDER
from database.models import get_session, get_session_shots

# Built-in PDF fonts (Helvetica) are Latin-1 only, so Cyrillic player names crash the export.
# First set whose regular style exists wins: Linux (DejaVu, fonts-dejavu-core), macOS, Windows.
_UNICODE_FONTS = [
    {
        "": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "B": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "I": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
    },
    {
        "": "/System/Library/Fonts/Supplemental/Arial.ttf",
        "B": "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "I": "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
    },
    {
        "": "C:/Windows/Fonts/arial.ttf",
        "B": "C:/Windows/Fonts/arialbd.ttf",
        "I": "C:/Windows/Fonts/ariali.ttf",
    },
]


class _ReportPDF(FPDF):
    def __init__(self) -> None:
        super().__init__()
        self.base_font = "Helvetica"
        self.unicode = False
        for fonts in _UNICODE_FONTS:
            if not Path(fonts[""]).exists():
                continue
            for style, path in fonts.items():
                self.add_font("Body", style, path if Path(path).exists() else fonts[""])
            self.base_font = "Body"
            self.unicode = True
            break

    def text_safe(self, text: str) -> str:
        if self.unicode:
            return text
        return text.encode("latin-1", "replace").decode("latin-1")

    def header(self) -> None:
        self.set_font(self.base_font, "B", 14)
        self.cell(0, 10, "Shooting Session Report", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(80, 80, 80)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font(self.base_font, "I", 8)
        self.set_text_color(150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def export_pdf(session_id: int, target_image_path: Optional[str] = None) -> Path:
    session = get_session(session_id)
    shots = get_session_shots(session_id)
    total_score = sum(s["score"] for s in shots)
    max_score = len(shots) * 10

    pdf = _ReportPDF()
    font = pdf.base_font
    pdf.add_page()
    pdf.set_font(font, size=11)
    pdf.set_text_color(30, 30, 30)

    # Session metadata
    pdf.cell(0, 8, pdf.text_safe(f"Player: {session['player_name']}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Started: {(session['started_at'] or '')[:19]}", new_x="LMARGIN", new_y="NEXT")
    if session.get("finished_at"):
        pdf.cell(0, 8, f"Finished: {session['finished_at'][:19]}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Target image (optional)
    if target_image_path and Path(target_image_path).exists():
        pdf.image(target_image_path, x=10, w=80)
        pdf.ln(4)

    # Shots table
    col_widths = [20, 22, 28, 42]
    headers = ["Shot #", "Score", "Cumulative", "Timestamp"]

    pdf.set_font(font, "B", 10)
    pdf.set_fill_color(230, 230, 230)
    for i, h in enumerate(headers):
        pdf.cell(col_widths[i], 8, h, border=1, fill=True)
    pdf.ln()

    pdf.set_font(font, size=10)
    cumulative = 0
    for idx, shot in enumerate(shots):
        cumulative += shot["score"]
        ts = (shot["timestamp"] or "")[:19]
        row = [str(shot["shot_number"]), str(shot["score"]), str(cumulative), ts]
        fill = idx % 2 == 0
        pdf.set_fill_color(245, 245, 245) if fill else pdf.set_fill_color(255, 255, 255)
        for i, val in enumerate(row):
            pdf.cell(col_widths[i], 7, val, border=1, fill=fill)
        pdf.ln()

    pdf.ln(6)
    pdf.set_font(font, "B", 13)
    pdf.set_text_color(20, 80, 200)
    pdf.cell(0, 10, f"Total Score: {total_score} / {max_score}", new_x="LMARGIN", new_y="NEXT")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    safe_name = session["player_name"].replace(" ", "_")
    path = OUTPUT_FOLDER / f"session_{session_id}_{safe_name}.pdf"
    pdf.output(str(path))
    return path
