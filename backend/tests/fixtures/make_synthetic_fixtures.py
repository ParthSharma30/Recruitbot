"""Generates the SYNTHETIC test fixtures in this folder (never used outside backend/tests/).

    uv run python backend/tests/fixtures/make_synthetic_fixtures.py

All people, contact details and institutions here are invented; e-mail uses the reserved example.com domain.
"""

from __future__ import annotations

from pathlib import Path

import docx
from docx.shared import Pt
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent

# (kind, text) with kind in {"name", "plain", "header", "bullet"}
RESUME_01: list[tuple[str, str]] = [
    ("name", "Synthetic Candidate One"),
    ("plain", "synthetic.candidate01@example.com | +91 98765 43210 | linkedin.com/in/synthetic-candidate-01"),
    ("plain", "Bengaluru, India"),
    ("header", "SUMMARY"),
    ("plain", "Backend engineer with 4 years of experience building data-intensive Python services."),
    ("header", "EXPERIENCE"),
    ("plain", "Software Engineer | Infosys | Jan 2021 – Present"),
    ("bullet", "Developed Python microservices on AWS that processed 2 million records per day."),
    ("bullet", "Reduced API latency by 35% by introducing Redis caching."),
    ("bullet", "Led a team of 4 engineers to migrate CI/CD pipelines to GitHub Actions."),
    ("plain", "Associate Engineer | Wipro | Jul 2019 – Dec 2020"),
    ("bullet", "Built REST APIs in Django serving 10,000 users."),
    ("bullet", "Improved test coverage from 40% to 85% using pytest."),
    ("header", "EDUCATION"),
    ("plain", "B.Tech in Computer Science, Synthetic Institute of Technology, 2015 – 2019"),
    ("plain", "CGPA 8.4/10"),
    ("header", "TECHNICAL SKILLS"),
    ("plain", "Python, Django, FastAPI, PostgreSQL, Redis, Docker, Kubernetes, AWS"),
    ("plain", "Machine Learning, scikit-learn, pandas, NumPy"),
    ("header", "PROJECTS"),
    ("plain", "Resume Ranker (2022)"),
    ("bullet", "Implemented a semantic search prototype with sentence transformers and FAISS."),
    ("header", "CERTIFICATIONS"),
    ("plain", "AWS Certified Developer – Associate (2022)"),
]


def write_pdf(path: Path, rows: list[tuple[str, str]]) -> None:
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle("synthetic fixture")
    _, height = A4
    y = height - 50
    for kind, text in rows:
        if kind == "name":
            c.setFont("Helvetica-Bold", 16)
            c.drawString(50, y, text)
            y -= 22
            continue
        if kind == "header":
            y -= 6
            c.setFont("Helvetica-Bold", 11)
            c.drawString(50, y, text)
        elif kind == "bullet":
            c.setFont("Helvetica", 10)
            c.drawString(60, y, "• " + text)
        else:
            c.setFont("Helvetica", 10)
            c.drawString(50, y, text)
        y -= 15
    c.showPage()
    c.save()


def write_docx(path: Path, rows: list[tuple[str, str]]) -> None:
    d = docx.Document()
    for kind, text in rows:
        style = "List Bullet" if kind == "bullet" else None
        p = d.add_paragraph(style=style)
        run = p.add_run(text)
        run.font.name = "Calibri"
        run.font.size = Pt(16 if kind == "name" else 11 if kind == "header" else 10)
        run.bold = kind in ("name", "header")
    d.core_properties.title = "synthetic fixture"
    d.save(str(path))


def write_two_column_pdf(path: Path) -> None:
    """Name spans the page; left column = skills/education, right column = experience."""
    c = canvas.Canvas(str(path), pagesize=A4)
    _, height = A4
    c.setFont("Helvetica-Bold", 16)
    c.drawString(200, height - 50, "Synthetic Candidate Two")
    c.setFont("Helvetica", 10)
    c.drawString(160, height - 66, "synthetic.candidate02@example.com | +91 91234 56789")
    left = ["SKILLS", "Python", "SQL", "Tableau", "Excel", "Statistics", "", "EDUCATION",
            "M.Sc. Statistics", "Synthetic University", "2016 – 2018", "B.Sc. Mathematics", "2013 – 2016",
            "", "LANGUAGES", "English", "Hindi"]
    right = ["EXPERIENCE", "Data Analyst | Flipkart | Mar 2019 – Present",
             "• Built Tableau dashboards used by 120 managers.",
             "• Automated weekly reporting in Python, saving 6 hours per week.",
             "• Analysed 3 million orders to find churn drivers.",
             "Junior Analyst | Swiggy | Jun 2018 – Feb 2019",
             "• Cleaned and joined SQL tables for the growth team.",
             "• Presented A/B test results to product leads every sprint."]
    y0 = height - 100
    for i, text in enumerate(left):
        c.setFont("Helvetica-Bold" if text.isupper() else "Helvetica", 10)
        c.drawString(40, y0 - 15 * i, text)
    for i, text in enumerate(right):
        c.setFont("Helvetica-Bold" if text.isupper() else "Helvetica", 10)
        c.drawString(250, y0 - 15 * i, text)
    c.showPage()
    c.save()


def write_scanned_like_pdf(path: Path) -> None:
    """Almost no extractable text (stands in for an image-only scan)."""
    c = canvas.Canvas(str(path), pagesize=A4)
    c.rect(50, 400, 400, 300, fill=1)
    c.setFont("Helvetica", 8)
    c.drawString(50, 380, "page 1")
    c.showPage()
    c.save()


def main() -> None:
    write_pdf(HERE / "synthetic_resume_01.pdf", RESUME_01)
    write_docx(HERE / "synthetic_resume_01.docx", RESUME_01)
    write_two_column_pdf(HERE / "synthetic_resume_02_two_column.pdf")
    write_scanned_like_pdf(HERE / "synthetic_resume_03_scanned.pdf")
    print("synthetic fixtures written to", HERE)


if __name__ == "__main__":
    main()
