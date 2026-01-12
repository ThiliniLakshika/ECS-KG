import string
from nltk.tokenize import word_tokenize,sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

def preprocess_text(text):
    """Perform basic text preprocessing steps."""
    # Convert text to lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Tokenization
    tokens = word_tokenize(text)

    # Remove punctuation and special characters -new
    tokens = [word for word in tokens if word.isalnum()]

     # Remove stopwords - new
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]

    # Lemmatization - new
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    #return tokens
    return ' '.join(tokens)

def preprocess_text_word2vec(text):
    # """Preprocess the text."""
    # # Convert text to lowercase
    # text = text.lower()
    
    # # Remove punctuation
    # text = text.translate(str.maketrans('', '', string.punctuation))
    
    # # Tokenize the text into words
    # words = word_tokenize(text)
    
    # # Remove stop words
    # stop_words = set(stopwords.words('english'))
    # words = [word for word in words if word not in stop_words]
    
    # return words
    # Tokenize sentences
    sentences = sent_tokenize(text)
    
    # Tokenize words and remove stopwords
    stop_words = set(stopwords.words('english'))
    processed_sentences = []
    for sentence in sentences:
        words = word_tokenize(sentence)
        words = [w.lower() for w in words if w.isalnum() and w not in stop_words]
        processed_sentences.append(words)
    
    return processed_sentences

#function to process tesxt data fro word embedding using word2vec
def preprocess_text_forEmbedding(raw_text):
    # Tokenize sentences
    sentences = sent_tokenize(raw_text)
    
    # Tokenize words and remove stopwords
    stop_words = set(stopwords.words('english'))
    processed_sentences = []
    for sentence in sentences:
        words = word_tokenize(sentence)
        words = [w.lower() for w in words if w.isalnum() and w not in stop_words]
        processed_sentences.append(words)
    
    return processed_sentences