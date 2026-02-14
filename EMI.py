import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

!pip install rapidfuzz
from rapidfuzz import fuzz


model = SentenceTransformer("all-MiniLM-L6-v2")


greetings = ["hi", "hello", "hey", "good morning", "good evening"]


dataset = [
    {
        "question": "What is my loan eligibility?",
        "answer": "Loan eligibility depends on income, credit score and employment status."
    },
    {
        "question": "How can I check my EMI schedule?",
        "answer": "You can check your EMI schedule in your loan account dashboard."
    },
    {
        "question": "What is the current home loan interest rate?",
        "answer": "Interest rates vary based on bank policies."
    }
]

questions = [item["question"] for item in dataset]
dataset_embeddings = model.encode(questions)


def check_greeting(user_input):
    for word in greetings:
        score = fuzz.ratio(user_input.lower(), word)
        if score > 80:
            return "Hello! 😊 How can I help you today?"
    return None


def find_answer(user_input):
    user_embedding = model.encode([user_input])
    similarity = cosine_similarity(user_embedding, dataset_embeddings)

    best_index = np.argmax(similarity)
    best_score = similarity[0][best_index]

    if best_score > 0.65:
        return dataset[best_index]["answer"]
    else:
        return None


def chatbot(user_input):
    

    greet = check_greeting(user_input)
    if greet:
        return greet

    answer = find_answer(user_input)
    if answer:
        return answer

    return "Sorry, I didn't understand that properly."


if __name__ == "__main__":
    while True:
        query = input("You: ")
        if query.lower() == "exit":
            break
        response = chatbot(query)
        print("Bot:", response)
