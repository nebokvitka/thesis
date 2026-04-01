import pandas as pd

# завантаження датасету
df = pd.read_csv("dataset.csv")

print(df.shape)        # скільки рядків і колонок
print(df.columns)      # назви колонок
print(df.head(3))

# перевірка пропусків
print(df.isnull().sum())

# перевірка кількості класів
print(df['label'].value_counts())

# Завантаження файлів
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

print("=== TRAIN DATASET ===")
print("Загальна кількість текстів:", len(train_df))
print("Кількість по класах:")
print(train_df['label_num'].value_counts())

print("\n=== TEST DATASET ===")
print("Загальна кількість текстів:", len(test_df))
print("Кількість по класах:")
print(test_df['label_num'].value_counts())
