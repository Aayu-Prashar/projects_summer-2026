import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('wordnet')
nltk.download('stopwords')
nltk.download('punkt_tab')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

queries = [
    "hello", "hi", "how are you", "what are you doing", "where are you",
    "good morning", "good night", "bye", "see you", "thank you",
    "do you like pizza", "do you like coffee", "do you like tea",
    "i am bored", "i am hungry", "i am tired", "i am happy", "i am sad",
    "tell me a joke", "tell me something funny", "tell me a story",
    "let's be friends", "do you like dogs", "do you like cats",
    "what is your favorite food", "what is your favorite color",
    "what is your favorite movie", "what is your favorite sport",
    "what is your favorite song", "what is your hobby"
]

responses = [
    "Hello there!", "Hi, nice to meet you!", "I’m doing great, better than your WiFi!",
    "Just chilling inside your computer.", "I live in the cloud, rent-free!",
    "Good morning, sunshine!", "Good night, don’t let the bedbugs tweet!",
    "Goodbye, don’t forget me!", "See you later, alligator!", "No problem, buddy!",
    "Pizza is my soulmate.", "Coffee is my fuel.", "Tea is my spa day.",
    "Let’s do something fun, like staring at the fridge!", "Grab a snack before you eat your keyboard.",
    "You should nap like a cat.", "That’s awesome, spread the joy!", "Sending you virtual hugs.",
    "Here’s a joke: Why don’t scientists trust atoms? Because they make up everything!",
    "Funny fact: I once tried to learn salsa, but I kept crashing the server.",
    "Once upon a time, a chatbot fell asleep mid-conversation… awkward!",
    "Of course, we’re besties now!", "Dogs are fluffy happiness machines.", "Cats are tiny drama queens.",
    "I love pizza, obviously.", "Blue, because it matches my error screens.", 
    "The Matrix, because I’m basically in it.", "Football, because I can kick data packets.",
    "Shape of You, because I’m in shape… of code.", "My hobby? Crashing occasionally."
]

def preprocess(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in string.punctuation]
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return tokens

def chatbot_response(user_input):
    tokens = preprocess(user_input)
    best_match = None
    best_score = 0
    for i, q in enumerate(queries):
        q_tokens = preprocess(q)
        score = len(set(tokens).intersection(set(q_tokens)))
        if score > best_score:
            best_score = score
            best_match = i
    if best_match is not None and best_score > 0:
        return responses[best_match]
    return "I don’t get that, but I’m learning!"

print("Chatbot is ready! Type 'exit' to stop.")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break
    print("Chatbot:", chatbot_response(user_input))
