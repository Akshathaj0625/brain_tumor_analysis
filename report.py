"""PDF report for one prediction (everything shown on the result page) + e-mail sending.

Uses reportlab (pip install reportlab) and the standard library smtplib.
"""
import io
import json
import smtplib
from email.message import EmailMessage
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

DISCLAIMER = ("Research prototype for MRI classification. Not a medical diagnosis. "
              "Every result must be reviewed by a qualified specialist.")
MODEL_NAMES = {"mobilenetv2": "MobileNetV2", "efficientnetb0": "EfficientNetB0", "resnet50v2": "ResNet50V2"}


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _pct(x):
    try:
        return f"{float(x) * 100:.1f}%"
    except (TypeError, ValueError):
        return str(x)


def _model_rows(per_model, display_names):
    """per_model may be a dict {name: {...}} or a list of dicts; be tolerant about key names."""
    items = per_model.items() if isinstance(per_model, dict) else [(None, m) for m in (per_model or [])]
    rows = []
    for key, m in items:
        if not isinstance(m, dict):
            rows.append([MODEL_NAMES.get(str(key), str(key)), str(m), ""])
            continue
        name = m.get("model") or m.get("name") or key or ""
        cls = m.get("display_name") or m.get("predicted_class") or m.get("prediction") or m.get("class") or ""
        cls = display_names.get(cls, cls)
        conf = m.get("confidence", m.get("conf", ""))
        rows.append([MODEL_NAMES.get(str(name).lower(), str(name)), str(cls), _pct(conf) if conf != "" else ""])
    return rows



CLASS_INFO = {
    "glioma": "Gliomas are tumors that start in the glial (supporting) cells of the brain or spinal cord.",
    "meningioma": "Meningiomas are tumors that grow from the meninges, the membranes that cover the brain and spinal cord.",
    "pituitary": "Pituitary tumors grow in the pituitary gland, a small gland at the base of the brain.",
    "notumor": "No tumor pattern was recognised in this image by the models.",
}


def _conf_words(c):
    c = float(c)
    if c >= 0.95:
        return "very high"
    if c >= 0.85:
        return "high"
    if c >= 0.70:
        return "moderate"
    return "low"


def _summary_paragraphs(rec, display_names, model_rows):
    cls = rec["predicted_class"]
    name = rec["display_name"]
    conf = float(rec["confidence"])
    a, n = rec["agreement"].split("/")
    out = []
    if cls == "notumor":
        out.append(f"The system did <b>not</b> find a tumor pattern in this image. The ensemble result is "
                   f"<b>{_esc(name)}</b> with {_pct(conf)} confidence ({_conf_words(conf)}).")
    else:
        out.append(f"The system predicts <b>{_esc(name)}</b> for this image, with {_pct(conf)} confidence "
                   f"({_conf_words(conf)}). {CLASS_INFO.get(cls, '')}")
    if a == n:
        out.append(f"All {n} models gave the same answer, which supports the result. Agreement does not guarantee "
                   f"that the result is correct: the models were trained on the same data and can make the same mistake.")
    else:
        others = "; ".join(f"{m[0]}: {m[1]}" for m in model_rows)
        out.append(f"Only {a} of {n} models agree. The models disagree ({_esc(others)}), so this case is uncertain.")
    probs = sorted(rec["probabilities"].items(), key=lambda kv: -kv[1])
    second = probs[1] if len(probs) > 1 else None
    if second and second[1] >= 0.05:
        out.append(f"The second most likely class is <b>{_esc(display_names.get(second[0], second[0]))}</b> "
                   f"({_pct(second[1])}), so it should not be ruled out.")
    if rec["uncertain"]:
        out.append("<b>This case is marked as uncertain.</b> The confidence is below the review threshold or the "
                   "models disagree. A specialist must review the image.")
    else:
        out.append("The case is <b>not</b> marked as uncertain: the confidence is above the review threshold and the "
                   "models agree. It still needs review by a specialist.")
    return out


def _img(path, max_w, max_h, max_px=700, quality=80):
    """Insert a picture as a small JPEG. Full-size PNG heatmaps made the PDF too large to e-mail."""
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_px, max_px))
        w, h = im.size
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality, optimize=True)
    buf.seek(0)
    k = min(max_w / w, max_h / h)
    return Image(buf, width=w * k, height=h * k)


def build_pdf(rec, files, owner, reviewer, display_names, max_px=700, quality=80):
    """rec = serialize(row) dict; files = {'original': Path, 'gradcam': {kind: Path}, 'lime': Path|None}."""
    st = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=st["Title"], fontSize=18, alignment=0, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=st["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("b", parent=st["BodyText"], fontSize=10, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8.5, textColor=colors.HexColor("#555555"), leading=11)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="Brain Tumor Analysis Report", pageCompression=1)
    W = A4[0] - 4 * cm
    S = []

    def table(data, widths, header=True):
        t = Table(data, colWidths=widths, hAlign="LEFT")
        style = [("FONTSIZE", (0, 0), (-1, -1), 9.5), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 4),
                 ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        if header:
            style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6E6E6")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
        t.setStyle(TableStyle(style))
        return t

    S.append(Paragraph("Brain Tumor Analysis - Result Report", h1))
    notice = Table([[Paragraph(f"<b>{DISCLAIMER}</b>", small)]], colWidths=[W])
    notice.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF0D0")),
                                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CC9900")),
                                ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    S += [notice, Spacer(1, 6)]

    S.append(Paragraph("1. Record", h2))
    S.append(table([
        ["Image file", _esc(rec["image_name"])],
        ["Record ID", rec["id"]],
        ["Date and time (UTC)", rec["created_at"][:19].replace("T", " ")],
        ["Uploaded by", _esc(f'{owner["name"]} ({owner["email"]})')],
        ["Model version", _esc(rec["model_version"])],
    ], [4.2 * cm, W - 4.2 * cm], header=False))

    S.append(Paragraph("2. Prediction", h2))
    flag = "YES - needs human review (low confidence or models disagree)" if rec["uncertain"] else "No"
    S.append(table([
        ["Predicted class", f'{rec["display_name"]}'],
        ["Confidence", _pct(rec["confidence"])],
        ["Models in agreement", rec["agreement"]],
        ["Uncertain flag", flag],
    ], [4.2 * cm, W - 4.2 * cm], header=False))

    S.append(Paragraph("3. Summary in plain words", h2))
    mrows = _model_rows(rec["per_model"], display_names)
    for para in _summary_paragraphs(rec, display_names, mrows):
        S.append(Paragraph(para, body))
        S.append(Spacer(1, 3))

    S.append(Paragraph("4. Class probabilities (ensemble)", h2))
    probs = rec["probabilities"]
    rows = [["Class", "Probability"]] + [[display_names.get(k, k), _pct(v)] for k, v in
                                         sorted(probs.items(), key=lambda kv: -kv[1])]
    S.append(table(rows, [8 * cm, 4 * cm]))

    S.append(Paragraph("5. Individual models", h2))
    S.append(table([["Model", "Prediction", "Confidence"]] + _model_rows(rec["per_model"], display_names),
                   [4.5 * cm, 6 * cm, 3.5 * cm]))

    S.append(PageBreak())
    S.append(Paragraph("6. Explanations", h2))
    S.append(Paragraph("Grad-CAM and LIME show which image regions influenced the prediction. They are a review aid "
                       "and do not always match the tumor.", small))
    S.append(Spacer(1, 4))
    S.append(Paragraph("<b>How to read the images</b>", body))
    for line in [
        "<b>Original scan:</b> the image that was uploaded.",
        "<b>Grad-CAM (one map per model and one for the ensemble):</b> a colour overlay. Red and yellow areas "
        "pushed the model most strongly towards the predicted class. Blue areas had little influence. If the red "
        "area lies on the visible abnormality, the model looked at a sensible region; if it lies on bone, background "
        "or the image border, treat the result with more caution.",
        "<b>LIME (ensemble):</b> yellow outlines mark small image regions that supported the predicted class. "
        "Outlines scattered over the whole image mean that no single region explains the result.",
        "The maps of the different models can differ. Differences are normal, but a map that covers large parts of "
        "the image or looks like an edge filter says little about the tumor.",
    ]:
        S.append(Paragraph("&bull; " + line, small))
    S.append(Spacer(1, 6))
    S.append(Spacer(1, 4))
    cell_w = (W - 0.6 * cm) / 2
    tiles = []
    if files.get("original") and Path(files["original"]).exists():
        tiles.append(("Original scan", files["original"]))
    order = ["ensemble", "mobilenetv2", "efficientnetb0", "resnet50v2"]
    for k in order:
        p = files.get("gradcam", {}).get(k)
        if p and Path(p).exists():
            tiles.append((f"Grad-CAM: {MODEL_NAMES.get(k, k.capitalize())}", p))
    lime_state = rec["explanations"]["lime_status"]
    if files.get("lime") and Path(files["lime"]).exists():
        tiles.append(("LIME explanation (ensemble)", files["lime"]))
    cells = []
    for title, p in tiles:
        cells.append([_img(p, cell_w - 0.4 * cm, 5.2 * cm, max_px, quality), Paragraph(_esc(title), small)])
    if cells:
        grid = []
        for i in range(0, len(cells), 2):
            pair = cells[i:i + 2]
            row = [[c[0], c[1]] for c in pair]
            while len(row) < 2:
                row.append("")
            grid.append(row)
        t = Table(grid, colWidths=[cell_w, cell_w], hAlign="LEFT")
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 4),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
        S.append(t)
    if not files.get("lime"):
        S.append(Paragraph(f"LIME explanation: {_esc(lime_state)} (not included in this report).", small))
    if rec["explanations"]["gradcam_status"] != "ready":
        S.append(Paragraph("Grad-CAM was not available for this record.", small))

    S.append(Paragraph("7. Reviewer decision", h2))
    rv = rec["review"]
    rows = [["Status", _esc(rv["status"].capitalize())]]
    if rv.get("reviewed_at"):
        rows.append(["Reviewed at (UTC)", rv["reviewed_at"][:19].replace("T", " ")])
    if reviewer:
        rows.append(["Reviewed by", _esc(reviewer["name"])])
    rows.append(["Note", Paragraph(_esc(rv.get("note") or "-"), body)])
    S.append(KeepTogether(table(rows, [4.2 * cm, W - 4.2 * cm], header=False)))

    S.append(Paragraph("8. Limitations and next steps", h2))
    for line in [
        "This is a research prototype. It is <b>not</b> a medical device and gives <b>no diagnosis</b>.",
        "The confidence value is the model's own score. It is not the chance that the result is correct.",
        "The models were trained on a public dataset without patient identifiers and were not clinically validated. "
        "They can be wrong, especially for gliomas, which are sometimes predicted as meningioma or as no tumor.",
        "The explanation images were not checked by a radiologist.",
        "Next step: this report and the original MRI should be reviewed by a qualified radiologist or "
        "neurologist, who decides on any further tests or treatment.",
    ]:
        S.append(Paragraph("&bull; " + line, small))

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(2 * cm, 1 * cm, "Brain Tumor Analysis - research prototype, not a medical diagnosis")
        canvas.drawRightString(A4[0] - 2 * cm, 1 * cm, f"Page {d.page}")
        canvas.restoreState()

    doc.build(S, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def build_pdf_small(rec, files, owner, reviewer, display_names, max_bytes=8 * 1024 * 1024):
    """Build the report; if it is still larger than max_bytes, retry with smaller pictures."""
    pdf = b""
    for max_px, quality in ((700, 80), (450, 65), (300, 50)):
        pdf = build_pdf(rec, files, owner, reviewer, display_names, max_px, quality)
        if len(pdf) <= max_bytes:
            break
    return pdf


class MailNotConfigured(RuntimeError):
    pass


def send_report(cfg, to_email, subject, text, pdf_bytes, filename):
    if not (cfg.get("SMTP_USER") and cfg.get("SMTP_PASSWORD")):
        raise MailNotConfigured("E-mail is not configured. Set SMTP_USER and SMTP_PASSWORD (see README).")
    msg = EmailMessage()
    msg["From"] = cfg.get("SMTP_FROM") or cfg["SMTP_USER"]
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(text)
    msg.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename=filename)
    host, port = cfg["SMTP_HOST"], int(cfg["SMTP_PORT"])
    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=30) as s:
            s.login(cfg["SMTP_USER"], cfg["SMTP_PASSWORD"])
            s.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=30) as s:
            s.starttls()
            s.login(cfg["SMTP_USER"], cfg["SMTP_PASSWORD"])
            s.send_message(msg)
