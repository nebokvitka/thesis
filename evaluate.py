import pandas as pd
import torch
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from datasets import Dataset

# ── 1. Завантажуємо тестові дані ─────────────────────────────────────────────
test_df = pd.read_csv("test.csv")

test_df = (
    test_df
    .groupby("label_num")
    .sample(n=500, random_state=42)
    .reset_index(drop=True)
)

print("Розмір тестової вибірки для MVP:")
print(test_df["label_num"].value_counts())

# ── 2. Завантажуємо модель ────────────────────────────────────────────────────
model_path = "./final_model_ua"
tokenizer  = AutoTokenizer.from_pretrained(model_path)
model      = AutoModelForSequenceClassification.from_pretrained(model_path)

# ── 3. Токенізація ────────────────────────────────────────────────────────────
def tokenize_function(examples):
    return tokenizer(
        examples["clean_text"],
        padding="max_length",
        truncation=True,
        max_length=256
    )

test_dataset   = Dataset.from_pandas(test_df)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# ── 4. Прогнози (Trainer) ─────────────────────────────────────────────────────
trainer     = Trainer(model=model)
predictions = trainer.predict(tokenized_test)
y_pred      = predictions.predictions.argmax(-1)
y_true      = test_df["label_num"].values

# ── 5. Звіт про класифікацію ──────────────────────────────────────────────────
print("\nЗвіт про класифікацію (MVP-оцінка):")
print(classification_report(y_true, y_pred, target_names=["Fake", "Trusted"]))

# ── 6. Матриця помилок ────────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Greens",
    xticklabels=["Fake", "Trusted"],
    yticklabels=["Fake", "Trusted"]
)
plt.title("Матриця помилок (MVP-оцінка)")
plt.ylabel("Справжні мітки")
plt.xlabel("Прогноз системи")
plt.tight_layout()
plt.savefig("fig_mvp_confusion_matrix.png")
plt.show()
print("Збережено: fig_mvp_confusion_matrix.png")

# ── 7. Аналіз деградації точності залежно від довжини тексту ─────────────────
print("\n── Аналіз залежності точності від довжини тексту ──")

# Довжина у словах (простий proxy без токенізатора)
test_df = test_df.copy()
test_df["text_len"]  = test_df["clean_text"].apply(lambda t: len(str(t).split()))
test_df["y_pred"]    = y_pred
test_df["correct"]   = (test_df["y_pred"] == test_df["label_num"]).astype(int)

# Розбиваємо на бакети за довжиною
bins   = [0, 50, 100, 200, 400, 10_000]
labels = ["0–50", "51–100", "101–200", "201–400", "400+"]
test_df["len_bucket"] = pd.cut(test_df["text_len"], bins=bins, labels=labels)

bucket_stats = (
    test_df.groupby("len_bucket", observed=True)["correct"]
    .agg(accuracy="mean", count="count")
    .reset_index()
)
bucket_stats["accuracy_pct"] = (bucket_stats["accuracy"] * 100).round(1)

print(bucket_stats.to_string(index=False))

# Графік деградації
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(
    bucket_stats["len_bucket"].astype(str),
    bucket_stats["accuracy_pct"],
    color=["#2d6a4f" if v >= 90 else "#74c69d" if v >= 75 else "#ffd166" for v in bucket_stats["accuracy_pct"]],
    edgecolor="white", width=0.6
)

# Анотації над стовпцями
for bar, (acc, cnt) in zip(bars, zip(bucket_stats["accuracy_pct"], bucket_stats["count"])):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.8,
        f"{acc}%\n(n={cnt})",
        ha="center", va="bottom", fontsize=10
    )

ax.set_ylim(0, 108)
ax.set_xlabel("Довжина тексту (кількість слів)", fontsize=12)
ax.set_ylabel("Точність (%)", fontsize=12)
ax.set_title("Деградація точності моделі залежно від довжини тексту", fontsize=13)
ax.axhline(y=90, color="gray", linestyle="--", alpha=0.5, label="Поріг 90%")
ax.legend()
plt.tight_layout()
plt.savefig("fig_accuracy_by_length.png")
plt.show()
print("Збережено: fig_accuracy_by_length.png")

# ── 8. Коротке резюме ─────────────────────────────────────────────────────────
short_acc = bucket_stats[bucket_stats["len_bucket"].isin(["0–50", "51–100"])]["accuracy_pct"].mean()
long_acc  = bucket_stats[bucket_stats["len_bucket"].isin(["201–400", "400+"])]["accuracy_pct"].mean()

print(f"\nСередня точність на коротких текстах (≤100 слів): {short_acc:.1f}%")
print(f"Середня точність на довгих текстах  (>200 слів):  {long_acc:.1f}%")

if short_acc - long_acc > 5:
    print("→ Підтверджено деградацію точності на довгих текстах.")
else:
    print("→ Суттєвої деградації не виявлено на даній вибірці.")