import json
import math
import gradio as gr
import torch
from pathlib import Path
from urllib.parse import urlparse
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentiment import analyze_sentiment, format_sentiment_result

# ── Налаштування ─────────────────────────────────────────────────────────────
device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "./final_model_ua"

print("⏳ Завантаження інтелектуальної системи...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
model     = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
model.eval()

THRESHOLD          = 8.25
SEGMENT_MAX_TOKENS = 256
SEGMENT_OVERLAP    = 50

# ── Завантаження бази доменів ─────────────────────────────────────────────────
_domains_path = Path(__file__).parent / "domains.json"
with open(_domains_path, encoding="utf-8") as f:
    _db = json.load(f)

FAKE_DOMAINS    = {e["domain"]: e for e in _db["fake"]}
TRUSTED_DOMAINS = {e["domain"]: e for e in _db["trusted"]}
print(f"✅ База доменів: {len(FAKE_DOMAINS)} ненадійних, {len(TRUSTED_DOMAINS)} перевірених")


def check_domain(url: str) -> tuple:
    if not url or not url.strip():
        return "не вказано", 0.0

    url = url.strip()

    # ── Розпізнаємо @назва як Telegram-канал ─────────────────────────────────
    if url.startswith("@"):
        channel = url.lower()  # напр. @GeneralStaffUA
        domain  = f"t.me/{channel[1:]}"
    elif "t.me/" in url:
        # повне посилання https://t.me/назва
        try:
            path   = urlparse(url if url.startswith("http") else "https://" + url).path
            handle = path.strip("/").split("/")[0]
            domain = f"t.me/{handle.lower()}"
        except Exception:
            return "невалідний URL", 0.0
    else:
        # звичайний сайт
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        try:
            domain = urlparse(url).netloc.lower()
            if domain.startswith("www."):
                domain = domain[4:]
        except Exception:
            return "невалідний URL", 0.0

    if domain in FAKE_DOMAINS:
        meta = FAKE_DOMAINS[domain]
        return (
            f"⚠️ ненадійне джерело ({domain})\n"
            f"   Причина: {meta['reason']}\n"
            f"   Реєстр: {meta['source']}",
            +15.0
        )
    elif domain in TRUSTED_DOMAINS:
        meta = TRUSTED_DOMAINS[domain]
        return (
            f"✅ перевірене джерело ({domain})\n"
            f"   {meta['reason']}\n"
            f"   Реєстр: {meta['source']}",
            -4.0
        )
    else:
        return f"🔍 невідоме джерело ({domain})", 0.0


def get_score_for_segment(ids, mask) -> float:
    with torch.no_grad():
        logits = model(
            input_ids=ids.unsqueeze(0).to(device),
            attention_mask=mask.unsqueeze(0).to(device)
        ).logits[0]
    return (logits[1] - logits[0]).item()


def predict_news(text: str, source_url: str) -> str:
    if not text or not text.strip():
        return "✍️ Будь ласка, введіть текст для аналізу."

    # ── 1. Текстовий аналіз (sliding window) ─────────────────────────────────
    enc  = tokenizer(text, return_tensors="pt", truncation=False, padding=False)
    ids  = enc["input_ids"][0]
    mask = enc["attention_mask"][0]
    seq_len = ids.shape[0]

    if seq_len <= SEGMENT_MAX_TOKENS:
        scores = [get_score_for_segment(ids, mask)]
    else:
        step, scores, start = SEGMENT_MAX_TOKENS - SEGMENT_OVERLAP, [], 0
        while start < seq_len:
            end = min(start + SEGMENT_MAX_TOKENS, seq_len)
            scores.append(get_score_for_segment(ids[start:end], mask[start:end]))
            if end == seq_len:
                break
            start += step

    text_score = sum(scores) / len(scores)
    n_segments = len(scores)

    # ── 2. Репутація джерела ──────────────────────────────────────────────────
    domain_status, domain_adj = check_domain(source_url)
    # ── 2б. Sentiment / лексичний аналіз ────────────────────────────────────
    sentiment_result  = analyze_sentiment(text)
    sentiment_adj     = sentiment_result["score_adjustment"]
    final_score = text_score + domain_adj + sentiment_adj

    # ── 3. Вердикт ────────────────────────────────────────────────────────────
    UNCERTAINTY_LOW  = THRESHOLD * 0.6
    UNCERTAINTY_HIGH = THRESHOLD * 0.8

    if final_score > THRESHOLD:
        verdict = "FAKE"
    elif UNCERTAINTY_LOW < final_score < UNCERTAINTY_HIGH:
        verdict = "UNKNOWN"
    else:
        verdict = "TRUE"

    # ── 4. Впевненість ────────────────────────────────────────────────────────
    # Базова впевненість — лише від тексту (не залежить від поправки джерела)
    scale = 3.0 / THRESHOLD
    base_confidence = min(99.0, 50.0 + abs(text_score) * scale * 15)

    # Бонус від джерела: перевірене або ненадійне → +5-10% до впевненості
    if domain_adj != 0.0:
        source_bonus = min(10.0, abs(domain_adj) * 1.5)
    else:
        source_bonus = 0.0

    confidence = round(min(99.0, base_confidence + source_bonus), 1)

    # ── 5. Формуємо відповідь ─────────────────────────────────────────────────
    lines = [] if verdict == "UNKNOWN" else [f"Впевненість: {confidence}%"]
    if n_segments > 1:
        lines.append(f"Сегментів проаналізовано: {n_segments}")
    lines.append(f"\nДжерело: {domain_status}")
    if domain_adj > 0:
        lines.append("⚠️ Репутація джерела підвищує ризик фейку")
    elif domain_adj < 0:
        lines.append("✅ Перевірене джерело підвищує впевненість у правдивості")

    lines.append(format_sentiment_result(sentiment_result))
    details = "\n".join(lines)

    if verdict == "UNKNOWN":
        return f"❓ НЕВИЗНАЧЕНО — потребує додаткової перевірки\n{details}"
    elif verdict == "FAKE":
        return f"🚩 ФЕЙК\n{details}"
    else:
        return f"✅ ПРАВДА\n{details}"


# ── Інтерфейс ─────────────────────────────────────────────────────────────────
CSS = """
#title h1 { margin-bottom: 0.2rem; }
#title p  { margin-top: 0.2rem; opacity: 0.85; }
.result-box textarea { font-size: 15px !important; line-height: 1.6 !important; }
"""

with gr.Blocks(theme=gr.themes.Soft(), css=CSS) as demo:
    gr.Markdown("""
<div id="title">
  <h1>📰 Виявлення дезінформації та пропаганди (укр.)</h1>
  <p>Авторка: <b>Анна-Марія Кудь</b> · Мультимодальний аналіз: текст + репутація джерела</p>
</div>
    """)

    with gr.Row():
        with gr.Column(scale=2):
            input_text = gr.Textbox(
                label="Текст новини",
                placeholder="Вставте текст новини сюди…",
                lines=10
            )
            source_url = gr.Textbox(
                label="Посилання на джерело (опційно)",
                placeholder="сайт: https://pravda.com.ua або Telegram: @GeneralStaffUA",
                lines=1
            )
            with gr.Row():
                submit_btn = gr.Button("🔎 Проаналізувати", variant="primary")
                clear_btn  = gr.Button("🧹 Очистити")

        with gr.Column(scale=1):
            output = gr.Textbox(
                label="Результат",
                interactive=False,
                lines=10,
                elem_classes=["result-box"],
                placeholder="Тут з'явиться вердикт…"
            )

    submit_btn.click(fn=predict_news, inputs=[input_text, source_url], outputs=output)
    clear_btn.click(fn=lambda: ("", "", ""), inputs=None, outputs=[input_text, source_url, output])
    gr.Markdown("ℹ️ **Примітка:** результат є автоматичною оцінкою моделі та не замінює фактчек.")

if __name__ == "__main__":
    demo.launch()