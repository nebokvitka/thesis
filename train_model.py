import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score

# 1. Завантаження та обмеження даних для швидкого MVP
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# Зменшуємо вибірку, щоб ноутбук не "задихнувся" (беремо по 2000 кожного класу)
train_df = train_df.groupby('label_num').sample(n=2000, random_state=42).reset_index(drop=True)
test_df = test_df.groupby('label_num').sample(n=500, random_state=42).reset_index(drop=True)

print(f"Новий обсяг даних для MVP: Навчання - {len(train_df)}, Тест - {len(test_df)}")

# Конвертуємо у формат Dataset
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

# 2. Підготовка токенізатора
model_name = "youscan/ukr-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples["clean_text"], padding="max_length", truncation=True, max_length=256)

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

tokenized_train = tokenized_train.rename_column("label_num", "labels")
tokenized_test = tokenized_test.rename_column("label_num", "labels")
tokenized_train = tokenized_train.remove_columns(["clean_text"])
tokenized_test = tokenized_test.remove_columns(["clean_text"])

# 3. Метрики (потрібні для твого звіту)
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="binary")
    }

# 4. Завантаження моделі
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 5. Оптимізовані налаштування для слабкого заліза
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=1,      # МІНІМУМ пам'яті (запобігає вильоту)
    gradient_accumulation_steps=16,    # Імітуємо батч 16 для стабільності
    num_train_epochs=1,                # 1 епохи достатньо для прототипу
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=50,
    save_strategy="no",                # Не витрачаємо час на збереження проміжних копій
    report_to="none"
)

# 6. Ініціалізація Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics
)

# 7. ЗАПУСК
print("Починається прискорене навчання модуля аналізу...")
trainer.train()

# 8. Збереження
model.save_pretrained("./final_model_ua")
tokenizer.save_pretrained("./final_model_ua")
print("MVP систему успішно збережено у 'final_model_ua'!")