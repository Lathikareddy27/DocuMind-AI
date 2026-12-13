
from rag_engine import generate_answer

# Sample retrieved passages
retrieved_chunks = [
    {
        "source": "Machine_Learning.pdf",
        "page": 4,
        "text": "Overfitting occurs when a model learns noise or peculiarities in training data. Training performance is strong but validation or test performance is weaker."
    },
    {
        "source": "Machine_Learning.pdf",
        "page": 4,
        "text": "Overfitting can be reduced using regularisation, early stopping, more training data, feature selection and cross-validation."
    }
]

# User question
query = "What is overfitting and how can we reduce it?"

# Generate AI answer
answer = generate_answer(query, retrieved_chunks)

print("\nAI GENERATED ANSWER:\n")
print(answer)
