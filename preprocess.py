import re
import pandas as pd
from sklearn.model_selection import train_test_split

# =========================
# 1) Завантаження датасету
# =========================
df = pd.read_csv("dataset.csv")

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nMissing values:\n", df.isnull().sum())
print("\nLabel distribution (raw):\n", df["label"].value_counts())

# =========================
# 2) Мінімальна підготовка
# =========================
# видаляємо технічну колонку-індекс, якщо є
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# залишаємо тільки потрібні колонки (можеш додати title/owner, якщо треба)
keep_cols = [c for c in ["title", "text", "label"] if c in df.columns]
df = df[keep_cols].copy()

# прибираємо рядки без тексту або label
df = df.dropna(subset=["text", "label"]).copy()

# =========================
# 3) Label -> числовий формат
# 0 = Fake, 1 = Trusted
# =========================
label_map = {"Fake": 0, "Trusted": 1}
df["label_num"] = df["label"].map(label_map)

# якщо зустрілись інші значення label — зупиняємось
if df["label_num"].isnull().any():
    unknown = df[df["label_num"].isnull()]["label"].unique()
    raise ValueError(f"Невідомі значення у label: {unknown}. Очікую лише {list(label_map.keys())}")

print("\nLabel distribution (numeric):\n", df["label_num"].value_counts())

# =========================
# 4) Очищення тексту (мінімальне і коректне)
# =========================
def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)                  # посилання
    text = re.sub(r"[^а-щьюяґєії\s]", " ", text)         # лишаємо укр. літери
    text = re.sub(r"\s+", " ", text).strip()             # зайві пробіли
    return text

df["clean_text"] = df["text"].apply(clean_text)

# прибираємо порожні тексти після очистки (інколи буває)
df = df[df["clean_text"].str.len() > 0].copy()

print("\nExample cleaned rows:")
print(df[["text", "clean_text", "label", "label_num"]].head(3))

# =========================
# 5) Train/Test split
# =========================
X = df["clean_text"]
y = df["label_num"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain size:", X_train.shape[0], "Test size:", X_test.shape[0])

# =========================
# 6) Збереження результатів
# =========================
# Повний очищений датасет
df.to_csv("preprocessed_dataset.csv", index=False)

# Окремо train/test (зручно для моделі)
train_df = pd.DataFrame({"clean_text": X_train, "label_num": y_train})
test_df = pd.DataFrame({"clean_text": X_test, "label_num": y_test})

train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)

print("\nSaved files:")
print("- preprocessed_dataset.csv")
print("- train.csv")
print("- test.csv")
