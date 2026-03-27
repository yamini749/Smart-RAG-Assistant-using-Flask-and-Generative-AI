from flask import Flask, request, render_template
from dotenv import load_dotenv

from utils.loader import load_documents
from utils.embeddings import create_vectorstore
from utils.rag_chain import get_qa_chain

load_dotenv()

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    answer = ""

    if request.method == "POST":
        query = request.form.get("query")

        if query:
            retriever, llm = get_qa_chain()

            docs = retriever.invoke(query)
            context = "\n".join([doc.page_content for doc in docs[:1]])

            prompt = f"""
Context:
{context}

Question: {query}

Give a short and clear answer based only on the context.
"""

            response = llm.invoke(prompt)

            # ✅ Clean output safely
            answer = str(response).strip()

            for word in ["Context:", "Question:", "Answer:"]:
                answer = answer.replace(word, "")

            # fallback
            if not answer or len(answer.strip()) == 0:
                answer = "No answer found from the given documents."

            print("ANSWER:", answer)

    return render_template("index.html", answer=answer)


@app.route("/setup")
def setup():
    docs = load_documents()
    create_vectorstore(docs)
    return {"message": "Vector DB created successfully!"}


if __name__ == "__main__":
    app.run(debug=True)