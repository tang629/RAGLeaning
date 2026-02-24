import os
import _io
from questions import question_table 
from langchain.tools import tool
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.agents import create_agent
from env import key,lang_chain_key
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_text_splitters import RecursiveCharacterTextSplitter
os.environ["OPENAI_API_KEY"] = key
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = lang_chain_key
model = ChatOpenAI(model="qwen-plus",
                   base_url="https://llm-pool-common.nlp.yuntingai.com",
                   temperature=0)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings
)
# bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))
# loader = WebBaseLoader(
#     web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
#     bs_kwargs={"parse_only": bs4_strainer},
# )
# docs = loader.load()

loader = PyMuPDFLoader(
    file_path=".\car_corpus.pdf"
    # 高级参数（可选）,      # 可选"blocks"(段落块) / "words"(单词坐标)
)
docs = loader.load()


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=256,  # chunk size (characters)
    chunk_overlap=200,  # chunk overlap (characters)
    add_start_index=True,  # track index in original document
)
all_splits = text_splitter.split_documents(docs)

print(f"Split blog post into {len(all_splits)} sub-documents.")
document_ids = vector_store.add_documents(documents=all_splits)

print(document_ids[:3])
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs
tools = [retrieve_context]
# If desired, specify custom instructions
prompt = (
    "You have access to a tool that retrieves context from a help file. "
    "Use the tool to help answer user queries."
)
agent = create_agent(model, tools, system_prompt=prompt)
def rewrite_query(original_query)->str:
    """用LLM改写查询，使其更适合检索"""
    prompt = f"""你是一个搜索查询优化专家。
用户提出了以下问题，请将其改写为更适合在文档库中检索的查询。
要求：
1. 提取关键概念和术语
2. 去除口语化表达
3. 如果问题模糊，扩展为更具体的表述

原始问题：{original_query}

改写后的检索查询："""
    return prompt
def Query(query:str,file:_io.TextIOWrapper=None):
    if not file:
        print("there is not file")
    output=[]
    for event in agent.stream(
    {"messages": [{"role": "user", "content": query}]},
    stream_mode="values",
    ):
        output.append(event["messages"][-1].content)
    file.write(f"query:{query}\n******\nanswer:{output}\n=========\n")
    print(f"{query}has been answered\n")
file=open("output256.txt","w",encoding="utf-8")
for question in question_table:
    Query(question,file)