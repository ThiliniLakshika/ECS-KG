import csv

# Function to read the CSV file and extract text data from the second column (used CNN dataset)
def read_csv(file_path):
    text_data = []
    title = []
    with open(file_path, mode='r', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader)  # Skip the header row
        for row in reader:
            if len(row) > 1 and row[1].strip():  # Ensure the second column is not empty
                text_data.append(row[2])
                title.append(row[1])
    return text_data,title