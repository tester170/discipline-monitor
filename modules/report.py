"""Отчёт Word о нарушениях дисциплины."""
import io
import os
from collections import Counter
from datetime import datetime

from docx import Document
from docx.shared import Cm, Pt


def build_report(journal, source, settings):
    """Документ Word (байты) по журналу нарушений."""
    doc = Document()
    doc.core_properties.author = "Система мониторинга дисциплины"
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(12)

    doc.add_heading("Отчёт о нарушениях дисциплины", level=1)
    doc.add_paragraph(f"Дата формирования: {datetime.now():%d.%m.%Y %H:%M}. Источник видео: {source}.")
    doc.add_paragraph("Параметры: " + ", ".join(f"{k} — {v}" for k, v in settings.items()) + ".")

    doc.add_heading("Итоги", level=2)
    doc.add_paragraph(f"Всего нарушений: {len(journal)}; нарушитель определён: "
                      f"{sum(e['Нарушитель'] != 'Неизвестный' for e in journal)}; "
                      f"не определён: {sum(e['Нарушитель'] == 'Неизвестный' for e in journal)}.")
    for kind, n in Counter(e["Нарушение"] for e in journal).most_common():
        doc.add_paragraph(f"{kind}: {n}", style="List Bullet")
    for name, n in Counter(e["Нарушитель"] for e in journal).most_common():
        doc.add_paragraph(f"{name}: {n}", style="List Bullet")

    doc.add_heading("Журнал нарушений", level=2)
    columns = ["№", "Начало", "Нарушение", "Длительность, с", "Нарушитель", "Сходство"]
    table = doc.add_table(rows=1, cols=len(columns), style="Light Grid Accent 1")
    for cell, name in zip(table.rows[0].cells, columns):
        cell.text = name
    for e in journal:
        for cell, name in zip(table.add_row().cells, columns):
            cell.text = "—" if e[name] is None else str(e[name])

    for e in journal:
        doc.add_heading(f"Нарушение №{e['№']}: {e['Нарушение']}", level=3)
        doc.add_paragraph(f"Начало: {e['Начало']}, длительность {e['Длительность, с']} с. "
                          f"Нарушитель: {e['Нарушитель']}. Видеофрагмент: {os.path.basename(e['Видео'])}.")
        if e["Лицо"] and os.path.exists(e["Лицо"]):
            doc.add_picture(e["Лицо"], width=Cm(3))

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
