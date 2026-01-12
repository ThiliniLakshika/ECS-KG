import pandas as pd
from datasets import Dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments

# Load the Kaggle News Category Dataset from the local machine
file_path = 'D:\\PHD\\Implementations\\KaggleEventDetection\\News_Category_Dataset_v3.json'  # Update this path to your file's location
df = pd.read_json(file_path, lines=True)

# Display the first few rows to understand the structure
print(df.head())

# Example preprocessing: Label event-like headlines manually
# Adjust this logic as needed to better suit your event detection criteria
df['label'] = df['headline'].apply(lambda x: 1 if "announces" in x or "launches" in x or "storm" in x else 0)

# Convert the dataset into a Hugging Face Dataset object
dataset = Dataset.from_pandas(df[['headline', 'label']].rename(columns={'headline': 'text'}))

# Load the BERT tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Tokenize the dataset
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# Load the BERT model for sequence classification
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# Define training arguments
training_args = TrainingArguments(
    output_dir='./results',          # output directory
    num_train_epochs=3,              # total number of training epochs
    per_device_train_batch_size=4,   # batch size per device during training
    per_device_eval_batch_size=8,    # batch size for evaluation
    warmup_steps=500,                # number of warmup steps for learning rate scheduler
    weight_decay=0.01,               # strength of weight decay
    logging_dir='./logs',            # directory for storing logs
    logging_steps=10,
)

# Initialize the Trainer
trainer = Trainer(
    model=model,                         # the instantiated Transformers model to be trained
    args=training_args,                  # training arguments, defined above
    train_dataset=tokenized_dataset,     # training dataset
)

# Fine-tune the model
trainer.train()

# Save the fine-tuned model
model.save_pretrained("./event_detection_model")

# Example new sentence for event detection
new_text = ["A new government policy is announced."]

# Tokenize the new text
inputs = tokenizer(new_text, padding="max_length", truncation=True, return_tensors="pt", max_length=128)

# Predict using the fine-tuned model
outputs = model(**inputs)
predictions = outputs.logits.argmax(dim=-1)

# Print the prediction (1: Event, 0: Non-Event)
print("Predicted Label:", predictions.item())  # Should return 1 for an event