from dmManager import VectorDBManager
from typing import List,Dict
import uuid
class OptimizedVectorDB(VectorDBManager):
    def  __init__(self,persist_directory:str="./chroma_db",index_type:str= "hnsw"):
        super().__init__(persist_directory=persist_directory)
        self.index_type=index_type
        self._optimize_index()
    def _optimize_index(self):
        if self.index_type=="hnsw":
            self.collection.modify(
                metadata={"hnsw:space": "cosine", "hnsw:M": 16, "hnsw:efConstruction": 200}
            )
    def batch_upload(self,documents:List[str],batch_size:int=100,metadatas:List[Dict]=None):
        total_docs=len(documents)
        for i in range(0,total_docs,batch_size):
            batch_docs=documents[i:i+batch_size]
            batch_meta=metadatas[i:i+batch_size]if metadatas else None
            batch_embeddings=self.embedder.batch_generate(batch_docs)
            batch_ids=[str(uuid.uuid4())for _ in range(len(batch_docs))]
            self.collection.add(
                documents=batch_docs,
                metadatas=batch_meta,
                embeddings=batch_embeddings,
                ids=batch_ids            
            )
        print(f"successfully batch add {total_docs} documents")
    def create_index(self, index_params: Dict = None):
        """创建优化索引"""
        default_params = {
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {"M": 16, "efConstruction": 200}
        }
        
        params = index_params or default_params
        print(f"创建索引: {params}")
def demo_vector_db():
    """演示向量数据库功能"""
    # 初始化向量数据库
    vector_db = OptimizedVectorDB()
    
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
    vector_db.batch_upload(documents, metadata)
    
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
demo_vector_db()