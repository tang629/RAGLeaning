import chromadb
from chromadb.config import Settings
import uuid
from typing  import List,Dict
from embedding import EmbeddingGenerator
class VectorDBManager:
    def __init__(self,persist_directory:str="./chroma_db"):
        self.client=chromadb.Client(
            Settings(
                persist_directory=persist_directory
            )
        )
        self.collection=self.client.get_or_create_collection(
            name="knowdledge_base",
            metadata={"hnsw:space": "cosine"} 
        )
        self.embedder=EmbeddingGenerator()
    def add_documents(self,documents:List[str],metadata:List[Dict]=None,ids:List[str]=None):
        if not documents:
            return
        embedding=self.embedder.batch_generate(documents)
        if ids is None:
            ids=[str(uuid.uuid4())for _ in range(len(documents))]
        if metadata is None:
            metadata=[{}for _ in range(len(documents))]
        self.collection.add(
            documents=documents,
            embeddings=embedding.tolist(),
            metadatas=metadata,
            ids=ids
        )
        print(f"successfully add {len(documents)} documents")
    def search_similar(self,query:str,top_k:int=5,filter_metadata:Dict=None)->List[Dict]:
        query_embedding=self.embedder.embeddings_generate([query])[0]
        results=self.collection.query(
           query_embeddings=[query_embedding.tolist()],
           n_results=top_k,
           where=filter_metadata,
           include=["documents","metadatas","distances"] 
        )
        return self._format_results(results)
    def _format_results(self,results:Dict)->List[Dict]:
        formatted=[]
        if results["documents"]:
            for i,(document,metadata,distance) in enumerate(zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )):
                formatted.append({
                    'rank':i+1,
                    'document':document,
                    'metadata':metadata,
                    'similarity':1-distance,
                    'distance':distance
                })
        return formatted
    def delete_documents(self,ids:List[str]=None,metadata:Dict=None):
        if ids:
            self.collection.delete(ids=ids)
        elif metadata:
            self.collection.delete(where=metadata)
        else:
            print("please input what you want to delete")
    def get_collection_stat(self)->Dict:
        return self.collection.count()
def demo_vector_db():
    """演示向量数据库功能"""
    # 初始化向量数据库
    vector_db = VectorDBManager()
    
    # 示例文档
    documents = [
        "机器学习是人工智能的重要分支，专注于算法开发",
        "深度学习使用神经网络处理复杂模式识别任务",
        "自然语言处理使计算机能够理解人类语言",
        "计算机视觉让机器能够看懂和理解图像内容",
        "强化学习通过试错机制学习最优决策策略"
    ]
    
    # 元数据
    metadata = [
        {"category": "AI", "source": "textbook", "year": 2023},
        {"category": "AI", "source": "research_paper", "year": 2022},
        {"category": "NLP", "source": "blog", "year": 2023},
        {"category": "CV", "source": "tutorial", "year": 2022},
        {"category": "RL", "source": "course", "year": 2023}
    ]
    
    # 添加文档
    vector_db.add_documents(documents, metadata)
    
    # 搜索相似文档
    query = "人工智能和机器学习的关系"
    results = vector_db.search_similar(query, top_k=3)
    
    print(f"查询: '{query}'")
    print("搜索结果:")
    for result in results:
        print(f"{result['rank']}. 相似度: {result['similarity']:.3f}")
        print(f"   文档: {result['document']}")
        print(f"   元数据: {result['metadata']}")
        print()

# 运行演示
# demo_vector_db()


