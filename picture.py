import pandas as pd
import matplotlib.pyplot as plt
import textwrap

df = pd.read_csv("preprocessed_dataset.csv")

# ВИБЕРИ ОДИН приклад (0 — перший рядок; можеш поставити 10, 100, 500 і т.д.)
row_idx = 0

text_before = str(df.loc[row_idx, "text"])
text_after  = str(df.loc[row_idx, "clean_text"])

# Обрізка + перенос рядків, щоб гарно влізло
def format_block(s: str, width: int = 55, max_chars: int = 900) -> str:
    s = s.replace("\n", " ")
    if len(s) > max_chars:
        s = s[:max_chars] + "..."
    return "\n".join(textwrap.wrap(s, width=width))

left_block  = format_block(text_before, width=55, max_chars=900)
right_block = format_block(text_after,  width=55, max_chars=900)

# Малюємо 2 колонки як окремі поля
fig = plt.figure(figsize=(14, 7))
fig.suptitle("Приклад тексту до та після попереднього опрацювання", fontsize=14)

ax1 = fig.add_subplot(1, 2, 1)
ax2 = fig.add_subplot(1, 2, 2)

for ax in (ax1, ax2):
    ax.axis("off")

ax1.set_title("Оригінальний текст (text)", fontsize=12)
ax2.set_title("Після очищення (clean_text)", fontsize=12)

# Вставляємо текст у рамку
bbox_style = dict(
    boxstyle="round,pad=0.6",
    facecolor="white",
    edgecolor="black",
    linewidth=1
)


ax1.text(0.02, 0.98, left_block, va="top", ha="left", fontsize=10, bbox=bbox_style)
ax2.text(0.02, 0.98, right_block, va="top", ha="left", fontsize=10, bbox=bbox_style)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("fig_2_2_before_after_cleaning.png", dpi=250)
plt.close()

print("Saved: fig_2_2_before_after_cleaning.png")
