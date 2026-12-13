
import os
from dotenv import load_dotenv
from google import genai

# -----------------------------------
# STEP 1: Load environment variables
# -----------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Check your .env file."
    )


# -----------------------------------
# STEP 2: Connect to Gemini
# -----------------------------------

client = genai.Client(api_key=api_key)

MODEL_NAME = "gemini-3.5-flash-lite"


# -----------------------------------
# STEP 3: Generate an answer using RAG
# -----------------------------------

def generate_answer(query, retrieved_chunks):

    # Prepare context from retrieved PDF passages
    context = ""

    for i, chunk in enumerate(retrieved_chunks, start=1):

        context += f"""
        Passage {i}
        Source: {chunk['source']}
        Page: {chunk['page']}
        Content: {chunk['text']}
        """

    # Create the prompt
    prompt = f"""
    You are a helpful AI assistant.

    Answer the user's question using ONLY the
    information provided in the context below.

    If the answer is not available in the context,
    clearly say that the documents do not contain
    enough information.

    Explain the answer in simple language.

    Context:
    {context}

    User Question:
    {query}

    Provide a clear and accurate answer.
    """

    # Send prompt to Gemini
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text
