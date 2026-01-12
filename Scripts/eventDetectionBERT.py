# This code finetune the pre-trained BERT model for event extraction. A separate dataset on event detection is used to finetune BERT model. 
import os
import xml.etree.ElementTree as ET
import torch
from transformers import BertTokenizer, BertForTokenClassification, Trainer, TrainingArguments
from torch.nn.utils.rnn import pad_sequence
from sklearn.model_selection import train_test_split

# Step 1: Parse XML dataset
def parse_xml(file_path):
    tree = ET.parse(file_path)
    root = tree.getroot()
    data = []
    
    # Extract the sentence from the root dataitem element
    sentence_element = root.find('sentence')  # Get the sentence element
    
    sentence = ""
    events = []
    
    # Step through sentence elements, considering text and event tags
    if sentence_element.text:
        sentence += sentence_element.text  # Start with any text before the first tag
    
    # Iterate through the elements within the sentence
    for element in sentence_element:
        if element.tag == 'event':  # If it's an event tag
            sentence += element.text  # Append the event word to the sentence
            events.append((element.text, element.tag))  # Save the event as a tuple (word, 'event')
        
        # Append the tail (text that comes after the event tag, or other tags)
        if element.tail:
            sentence += element.tail
    
    # Append the full sentence and events to the data
    data.append((sentence, events))
    
    return data

# Step 2: Read multiple XML files from a folder
def parse_multiple_xml(folder_path):
    all_data = []
    
    # Iterate through all files in the folder
    for file_name in os.listdir(folder_path):
        if file_name.endswith(".xml"):
            file_path = os.path.join(folder_path, file_name)
            data = parse_xml(file_path)
            all_data.extend(data)  # Combine all parsed data
    
    return all_data

# Step 3: Tokenize sentences and align labels
def tokenize_and_align_labels(sentence, events, tokenizer):
    tokens = tokenizer.tokenize(sentence)
    labels = [0] * len(tokens)  # 0 = non-event, 1 = event
    
    # Align the labels with tokens
    for event_text, event_tag in events:
        event_tokens = tokenizer.tokenize(event_text)
        
        # Find the start index of the event
        try:
            start_idx = next(i for i, t in enumerate(tokens) if t == event_tokens[0])
            for i in range(len(event_tokens)):
                if start_idx + i < len(labels):
                    labels[start_idx + i] = 1  # Label as event
        except StopIteration:
            # If event_text is not found in tokens, skip it
            continue
    
    return tokens, labels

# Step 4: Prepare Dataset class
class EventDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)

# Step 5: Pad labels to match the input token lengths
def pad_labels(all_labels, max_length):
    padded_labels = [label + [0] * (max_length - len(label)) for label in all_labels]
    return padded_labels

# Path to the folder containing XML files
folder_path = 'D:\\PHD\\Implementations\\eventDetectionDataset\\data\\testing\\'

# Parse XML files from the folder
data = parse_multiple_xml(folder_path)

# Step 6: Load the pre-trained BERT tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Tokenize and prepare the dataset
sentences, all_labels = [], []
for sentence, events in data:
    tokens, labels = tokenize_and_align_labels(sentence, events, tokenizer)
    sentences.append(tokens)
    all_labels.append(labels)

# Convert to BERT tokenization format
encodings = tokenizer(sentences, is_split_into_words=True, padding=True, truncation=True, return_tensors='pt')

# Pad the labels to match the tokenized sentence lengths
max_length = encodings['input_ids'].shape[1]  # Get max length after padding/truncation
padded_labels = pad_labels(all_labels, max_length)

# Prepare the dataset
dataset = EventDataset(encodings, padded_labels)

# Step 7: Fine-tune the pre-trained BERT model
model = BertForTokenClassification.from_pretrained("bert-base-uncased", num_labels=2)

# Split data into training and evaluation sets (80% train, 20% eval)
train_data, eval_data = train_test_split(dataset, test_size=0.2)

# Set training arguments
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
)

# Initialize Trainer for training
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=eval_data,  # Provide evaluation dataset
)

# Train the model
trainer.train()

# Save the fine-tuned model and tokenizer
model.save_pretrained("./event_extraction_model")
tokenizer.save_pretrained("./event_extraction_model")

print("Model fine-tuned and saved to './event_extraction_model'.")
