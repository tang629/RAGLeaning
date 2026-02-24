from dmManager import VectorDBManager
from api import LLM
from typing import Any,Dict,List
from env import key
class RAGSystem:
    def __init__(self,dmManager:VectorDBManager,key:str):
        self.dataBase=dmManager
        self.llm=LLM(key)
    def retrieve_and_generate(self,query:str,top_k:int=3)->Dict[str,Any]:
        docs=self.dataBase.search_similar(query,top_k)
        context=self._build_context(docs)
        prompt=self._build_prompt(context,query)
        response=self.llm.generate(prompt,is_show=False)
        return {
            'query':query,
            'docs':docs,
            'context':context,
            'prompt':prompt,
            'response':response
        }
    def _build_context(self,docs:List[Dict])->str:
        context_lines=[]
        for doc in docs:
            context_lines.append(f"- {doc['document']} (相似度: {doc['similarity']:.3f})")
        return "\n".join(context_lines)
    def _build_prompt(self,context:str,query:str)->str:
        prompt_template = f"""
基于以下上下文信息，请回答用户的问题。如果信息不足，请说明哪些方面无法回答。

上下文信息：
{context}

用户问题: {query}

请提供准确、简洁的回答，并引用相关上下文：
"""
        return prompt_template.strip()
def demo_rag_system():
    """演示RAG系统"""
    vector_db = VectorDBManager()
    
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
    rag_system = RAGSystem(vector_db,key)
    # 添加文档
    vector_db.add_documents(documents, metadata)
    query = "机器学习和深度学习有什么区别？"
    result = rag_system.retrieve_and_generate(query)
    
    print(f"问题: {result['query']}")
    print("\n检索到的文档:")
    for doc in result['docs']:
        print(f"- {doc['document'][:60]}... (相似度: {doc['similarity']:.3f})")
    
    print("\n生成的回答:")
    print(result['response'])

demo_rag_system()
