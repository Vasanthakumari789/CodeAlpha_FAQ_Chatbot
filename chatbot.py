from faq_data import faq_questions, faq_answers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Convert FAQ questions into vectors
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(faq_questions)

print("===== FAQ Chatbot =====")
print("Type 'exit' to quit.\n")

while True:
    user_question = input("You: ")

    if user_question.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    # Convert user question into vector
    user_vector = vectorizer.transform([user_question])

    # Calculate similarity
    similarity = cosine_similarity(user_vector, question_vectors)

    # Find best match
    best_match = similarity.argmax()

    # Check similarity score
    if similarity[0][best_match] > 0.2:
        print("Chatbot:", faq_answers[best_match])
    else:
        print("Chatbot: Sorry, I don't know the answer.")