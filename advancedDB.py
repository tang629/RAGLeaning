from dmManager import VectorDBManager
from typing import Dict,List
class AdvancedVectorDB(VectorDBManager):
    def _build_where_conditions(self,filters:Dict)->Dict:
        conditions={}
        for key,value in filters.items():
            if isinstance(value,list):
                conditions[key]={'$in':value}
            else:
                conditions[key]={'$eq':value}
        return {
            '$and':[{k:v}for k,v in conditions.items()]
        }
    def search_with_filters(self,query:str,filters:Dict,top_k:int=5)->List[Dict]:
        where_conditions=self._build_where_conditions(filters)
        query_embedding=self.embedder.embeddings_generate([query])[0]
        results=self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            where=where_conditions,
            n_results=top_k,
            include=['documents','metadatas','distances']
        )
        return self._format_results(results)
    
    def hybrid_search(self,query:str,keyword:str=None,top_k:int=5):
        vector_results=self.search_similar(query=query,top_k=top_k*2)
        if keyword:
            filter_result=[result for result in vector_results 
                           if keyword.lower() in result['document'].lower()]
            return filter_result[:top_k]
        return vector_results[:top_k]
def demo_advanced_features():
    """演示高级功能"""
    advanced_db = AdvancedVectorDB()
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
    advanced_db.add_documents(documents, metadata)
    # 元数据过滤搜索
    filters = {"category": "AI", "year": 2023}
    results = advanced_db.search_with_filters(
        "人工智能技术", 
        filters, 
        top_k=3
    )
    
    print("带过滤的搜索结果:")
    for result in results:
        print(f"- {result['document'][:50]}...")
        print(f"  元数据: {result['metadata']}")
    
    # 混合搜索
    hybrid_results = advanced_db.hybrid_search(
        "机器学习", 
        keyword="神经网络", 
        top_k=2
    )
    
    print("\n混合搜索结果:")
    for result in hybrid_results:
        print(f"- {result['document']}")

demo_advanced_features()
