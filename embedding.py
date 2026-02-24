import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List
class EmbeddingGenerator:
    def __init__(self,model_name:str='all-MiniLM-L6-v2'):
        self.model=SentenceTransformer(model_name)
        self.dimension=self.model.get_sentence_embedding_dimension()
        print(f"the model\'s dimension is {self.dimension}")
    def embeddings_generate(self,texts:List[str])->np.ndarray:
        if not texts:
            return np.array([])
        embeddings=self.model.encode(
            texts,
            convert_to_tensor=False,
            normalize_embeddings=True,
            show_progress_bar=True
        )
        return embeddings
    def batch_generate(self,texts:List[str],batch_size:int=32)->np.ndarray:
        all_embeddings=[]
        for i in range(0,len(texts),batch_size):
            batch=texts[i:i+batch_size]
            batch_embeddings=self.embeddings_generate(batch)
            all_embeddings.append(batch_embeddings)
        return np.vstack(all_embeddings)
        
# embedder=EmbeddingGenerator()
# texts = [
#     "机器学习是人工智能的重要分支",
#     "深度学习基于神经网络",
#     "自然语言处理让计算机理解人类语言"
# ]
# embeddings = embedder.batch_generate(texts)
# print(f"生成嵌入向量形状: {embeddings.shape}")

        