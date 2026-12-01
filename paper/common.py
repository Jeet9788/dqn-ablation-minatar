"""Shared pieces for the survey, paper, and slides builders.

Every reference below was checked against arXiv metadata, Crossref (by DOI),
or the publisher's proceedings page on 2026-10-20. Keys are what the text
cites; the list is printed in alphabetical order.
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
OUT = ROOT / "deliverables"

TITLE = "DQN Component Ablation on MinAtar"
AUTHORS = "Jeet Patel and Yash Patil"
COURSE = "CSCE 642: Deep Reinforcement Learning, Fall 2026, Texas A&M University"

REFERENCES = {
    "anthropic2026": "Anthropic. (2026). Claude (Opus 5 family) [Large language model]. Used via Claude Code, "
                     "October–December 2026. https://claude.ai",
    "agarwal2021": "Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). "
                   "Deep reinforcement learning at the edge of the statistical precipice. "
                   "Advances in Neural Information Processing Systems 34 (NeurIPS 2021). arXiv:2108.13264.",
    "bellemare2013": "Bellemare, M. G., Naddaf, Y., Veness, J., & Bowling, M. (2013). "
                     "The Arcade Learning Environment: An evaluation platform for general agents. "
                     "Journal of Artificial Intelligence Research, 47, 253–279. https://doi.org/10.1613/jair.3912",
    "bellemare2017": "Bellemare, M. G., Dabney, W., & Munos, R. (2017). "
                     "A distributional perspective on reinforcement learning. "
                     "Proceedings of the 34th International Conference on Machine Learning (ICML 2017). arXiv:1707.06887.",
    "colas2018": "Colas, C., Sigaud, O., & Oudeyer, P.-Y. (2018). "
                 "How many random seeds? Statistical power analysis in deep reinforcement learning experiments. "
                 "arXiv:1806.08295.",
    "fortunato2018": "Fortunato, M., Azar, M. G., Piot, B., Menick, J., Osband, I., Graves, A., Mnih, V., Munos, R., "
                     "Hassabis, D., Pietquin, O., Blundell, C., & Legg, S. (2018). "
                     "Noisy networks for exploration. International Conference on Learning Representations (ICLR 2018). "
                     "arXiv:1706.10295.",
    "henderson2018": "Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). "
                     "Deep reinforcement learning that matters. Proceedings of the AAAI Conference on Artificial "
                     "Intelligence, 32(1). https://doi.org/10.1609/aaai.v32i1.11694",
    "hernandez2019": "Hernandez-Garcia, J. F., & Sutton, R. S. (2019). "
                     "Understanding multi-step deep reinforcement learning: A systematic study of the DQN target. "
                     "arXiv:1901.07510.",
    "hessel2018": "Hessel, M., Modayil, J., van Hasselt, H., Schaul, T., Ostrovski, G., Dabney, W., Horgan, D., "
                  "Piot, B., Azar, M., & Silver, D. (2018). Rainbow: Combining improvements in deep reinforcement "
                  "learning. Proceedings of the AAAI Conference on Artificial Intelligence, 32(1). "
                  "https://doi.org/10.1609/aaai.v32i1.11796",
    "kingma2015": "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. "
                  "International Conference on Learning Representations (ICLR 2015). arXiv:1412.6980.",
    "lin1992": "Lin, L.-J. (1992). Self-improving reactive agents based on reinforcement learning, planning and "
               "teaching. Machine Learning, 8(3–4), 293–321. https://doi.org/10.1007/BF00992699",
    "machado2018": "Machado, M. C., Bellemare, M. G., Talvitie, E., Veness, J., Hausknecht, M., & Bowling, M. (2018). "
                   "Revisiting the Arcade Learning Environment: Evaluation protocols and open problems for general "
                   "agents. Journal of Artificial Intelligence Research, 61, 523–562. https://doi.org/10.1613/jair.5699",
    "mnih2013": "Mnih, V., Kavukcuoglu, K., Silver, D., Graves, A., Antonoglou, I., Wierstra, D., & Riedmiller, M. "
                "(2013). Playing Atari with deep reinforcement learning. NIPS Deep Learning Workshop 2013. "
                "arXiv:1312.5602.",
    "mnih2015": "Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., et al. (2015). Human-level control through deep "
                "reinforcement learning. Nature, 518(7540), 529–533. https://doi.org/10.1038/nature14236",
    "obando2021": "Obando-Ceron, J. S., & Castro, P. S. (2021). Revisiting Rainbow: Promoting more insightful and "
                  "inclusive deep reinforcement learning research. Proceedings of the 38th International Conference "
                  "on Machine Learning (ICML 2021). arXiv:2011.14826.",
    "schaul2016": "Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2016). Prioritized experience replay. "
                  "International Conference on Learning Representations (ICLR 2016). arXiv:1511.05952.",
    "sutton1988": "Sutton, R. S. (1988). Learning to predict by the methods of temporal differences. "
                  "Machine Learning, 3(1), 9–44. https://doi.org/10.1007/BF00115009",
    "sutton2018": "Sutton, R. S., & Barto, A. G. (2018). Reinforcement learning: An introduction (2nd ed.). MIT Press.",
    "vanhasselt2016": "van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double "
                      "Q-learning. Proceedings of the AAAI Conference on Artificial Intelligence, 30(1). "
                      "https://doi.org/10.1609/aaai.v30i1.10295",
    "wang2016": "Wang, Z., Schaul, T., Hessel, M., van Hasselt, H., Lanctot, M., & de Freitas, N. (2016). "
                "Dueling network architectures for deep reinforcement learning. Proceedings of the 33rd "
                "International Conference on Machine Learning (ICML 2016), PMLR 48. arXiv:1511.06581.",
    "young2019": "Young, K., & Tian, T. (2019). MinAtar: An Atari-inspired testbed for thorough and reproducible "
                 "reinforcement learning experiments. arXiv:1903.03176.",
}

AI_DISCLOSURE = (
    "AI use disclosure. Following the course policy, we used Claude (Anthropic, 2026), an AI assistant, to help "
    "implement and test the code, to draft and edit this text, and to locate sources. We ran every "
    "experiment ourselves; every number and figure comes from our own runs (logs in results/logs of the "
    "repository). We checked each reference against arXiv, Crossref, or the publisher's page, and checked "
    "each claim we attribute to a paper against that paper's text."
)


def new_document() -> Document:
    doc = Document()
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(1)
        section.top_margin = section.bottom_margin = Inches(1)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    return doc


def title_block(doc: Document, subtitle: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(TITLE)
    run.bold = True
    run.font.size = Pt(18)
    for text, size, italic in ((subtitle, 13, False), (AUTHORS, 11, False), (COURSE, 10, True)):
        q = doc.add_paragraph()
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = q.add_run(text)
        r.font.size = Pt(size)
        r.italic = italic


def para(doc: Document, text: str, bold_lead: str | None = None) -> None:
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead + " ").bold = True
    p.add_run(text)


def bullet(doc: Document, text: str, bold_lead: str | None = None) -> None:
    p = doc.add_paragraph(style="List Bullet")
    if bold_lead:
        p.add_run(bold_lead + " ").bold = True
    p.add_run(text)


def table(doc: Document, header: list[str], rows: list[list[str]], caption: str) -> None:
    cap = doc.add_paragraph()
    cap.add_run(caption).italic = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for cell, text in zip(t.rows[0].cells, header):
        cell.text = ""
        cell.paragraphs[0].add_run(text).bold = True
    for row in rows:
        cells = t.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = text
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


def figure(doc: Document, path: Path, caption: str, width: float = 6.5) -> None:
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9)


def references(doc: Document, keys: list[str]) -> None:
    doc.add_heading("References", level=1)
    for key in sorted(keys, key=lambda k: REFERENCES[k]):
        p = doc.add_paragraph(REFERENCES[key])
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        for r in p.runs:
            r.font.size = Pt(9.5)


def disclosure(doc: Document) -> None:
    p = doc.add_paragraph()
    r = p.add_run(AI_DISCLOSURE)
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
