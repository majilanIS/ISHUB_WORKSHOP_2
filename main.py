from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

###
# 1. Sample Documents
###

documents = [
    "My name is Chekole. I am a 3rd year Information Systems student at Addis Ababa University. I am passionate about technology, Artificial Intelligence, and web development. I enjoy learning new technologies and building software solutions that solve real-world problems.",
    "My projects include: 10 Academy training projects, an E-commerce web application, a real-time Chat Application, and a High School Website.",
    "I have hands-on experience in frontend and backend web development. I have worked with user interface design, form handling, application logic implementation, and basic database integration through academic and project-based learning.",
    "My main achievement is successfully completing intensive project-based training at 10 Academy and building fully functional web applications independently.",
    "My goal is to gain deep knowledge in AI-generated applications and intelligent systems. In the future, I aim to start my own technology business focused on AI-powered solutions."
]

docs = [Document(page_content=text) for text in documents]

###
# 2. Load Embedding Model
###

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

###
# 3. Create Vector Store
###

vectorStore = Chroma.from_documents(
    documents=docs,
    embedding=embedding,
    persist_directory='./docs_db'
)

print("Vector database created successfully.")

###
# 4. Similarity Search Function
###

def search_query(query, top_k=2):
    print(f"\nQuery: {query}")
    print(f"Top_k: {top_k}\n")

    results = vectorStore.similarity_search(query, k=top_k)

    for i, result in enumerate(results):
        print(f"Result {i+1}:")
        print(result.page_content)
        print("-" * 50)

###
# 5. Search Results
###

search_query("Who is Chekole?")
search_query("What projects have I done?")
search_query("What are my experiences?")
search_query("What is my main achievement?")
search_query("What is my goal?")