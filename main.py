from flask import Flask, request, jsonify
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_aws import ChatBedrock
from langchain_community.document_loaders import PyPDFLoader
from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()

app = Flask(__name__)

os.environ["LANGSMITH_TRACING"] = os.getenv("LANGSMITH_TRACING")
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["HUGGINGFACEHUB_API_TOKEN"] = os.getenv("HUGGINGFACEHUB_API_TOKEN")


llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    max_new_tokens=64,
    do_sample=False,
    repetition_penalty=1.03,
    timeout=10,
    provider="auto",  # let Hugging Face choose the best provider for you
)
model = ChatBedrock(model="anthropic.claude-3-5-sonnet-20240620-v1:0")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
vector_store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db",  # Where to save data locally, remove if not necessary
)


@app.route("/list", methods=["GET"])
def list_documents():
    """List all documents in the vector store collection."""
    try:
        # Get all documents from the collection
        all_docs = vector_store.get()

        # Extract unique source files from metadata
        source_files = set()
        documents_info = []

        if all_docs and "metadatas" in all_docs:
            for i, metadata in enumerate(all_docs.get("metadatas", [])):
                source_file = metadata.get(
                    "source", metadata.get("source_file", "unknown")
                )
                source_files.add(source_file)

                # Collect document info
                doc_info = {
                    "id": all_docs.get("ids", [])[i] if "ids" in all_docs else None,
                    "source": source_file,
                    "page": metadata.get("page", None),
                    "content_preview": (
                        all_docs.get("documents", [])[i][:1000]
                        if "documents" in all_docs
                        else None
                    ),
                }
                documents_info.append(doc_info)

        return (
            jsonify(
                {
                    "total_documents": len(documents_info),
                    "unique_source_files": list(source_files),
                    "documents": documents_info,
                }
            ),
            200,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/upload", methods=["POST"])
def upload_document():
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    # Save the uploaded PDF file temporarily
    file_path = f"uploads/{file.filename}"
    file.save(file_path)

    # Use PyPDFLoader to load the PDF file
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    assert len(docs) == 1
    print(f"Total characters: {len(docs[0].page_content)}")
    print(docs[0].page_content[:500])

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,  # chunk size (characters)
        chunk_overlap=20,  # chunk overlap (characters)
        add_start_index=True,  # track index in original document
    )
    all_splits = text_splitter.split_documents(docs)

    print(all_splits)

    vector_store.add_documents(documents=all_splits)

    return jsonify({"message": "PDF uploaded and content stored successfully."}), 201


@app.route("/delete", methods=["DELETE"])
def delete_document():
    """Delete documents by source file name (as returned by /list unique_source_files)."""
    data = request.json
    source_file_name = data.get("source")

    if not source_file_name:
        return jsonify({"error": "Source file name is required."}), 400

    try:
        # Handle both formats: with or without "uploads/" prefix
        # The source_file_name from unique_source_files might already include the path
        source_path = source_file_name
        if not source_file_name.startswith("uploads/"):
            source_path = f"uploads/{source_file_name}"

        # Get count before deletion to verify documents exist
        all_docs = vector_store.get(where={"source": source_path})
        before_count = (
            len(all_docs.get("ids", [])) if all_docs and "ids" in all_docs else 0
        )

        # Try deleting with "source" field (PyPDFLoader uses this)
        if before_count > 0:
            vector_store.delete(where={"source": source_path})
        else:
            # Try with "source_file" field as fallback
            all_docs = vector_store.get(where={"source_file": source_path})
            before_count = (
                len(all_docs.get("ids", [])) if all_docs and "ids" in all_docs else 0
            )
            if before_count > 0:
                vector_store.delete(where={"source_file": source_path})
            else:
                # Try without "uploads/" prefix
                all_docs = vector_store.get(where={"source": source_file_name})
                before_count = (
                    len(all_docs.get("ids", []))
                    if all_docs and "ids" in all_docs
                    else 0
                )
                if before_count > 0:
                    vector_store.delete(where={"source": source_file_name})

        if before_count == 0:
            return (
                jsonify(
                    {
                        "message": f"No documents found with source: {source_file_name}",
                        "deleted_count": 0,
                    }
                ),
                404,
            )

        return (
            jsonify(
                {
                    "message": f"Document(s) with source {source_file_name} deleted successfully.",
                    "deleted_count": before_count,
                }
            ),
            200,
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/query", methods=["POST"])
def query_model():
    user_query = request.json.get("query")
    if not user_query:
        return jsonify({"error": "Query string is required."}), 400

    # results = vector_store.similarity_search(
    #     user_query,
    #     k=2,
    # )
    # print("\n---break---\n".join([doc.page_content for doc in results]))
    # context = "\n".join([doc.page_content for doc in results])
    # prompt = f"As a hotel staff member, respond to the following inquiry:\n\nUser: {user_query}\n\nKnowledge:\n{context}\n\nResponse:"
    tools = [retrieve_context]
    prompt = (
        "You have access to a tool that retrieves context from a blog post. "
        "Use the tool to help answer user queries."
    )
    agent = create_agent(model, tools, system_prompt=prompt)
    for event in agent.stream(
        {"messages": [{"role": "user", "content": user_query}]},
        stream_mode="values",
    ):
        event["messages"][-1].pretty_print()
    # ai_msg = model.invoke([HumanMessage(content=prompt)])
    return jsonify({"response": event["message"][-1]}), 200


@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs


if __name__ == "__main__":
    app.run(debug=True)
