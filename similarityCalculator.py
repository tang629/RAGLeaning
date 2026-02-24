import numpy as np
from typing import List
class SimilarityCalculator:
    def cosinesimilarity(vec1:np.ndarray,vec2:np.ndarray)->float:
        dot_product=np.dot(vec1,vec2)
        norm1=np.linalg.norm(vec1)
        norm2=np.linalg.norm(vec2)
        return dot_product/(norm1*norm2)
    def euclidean_distance(vec1:np.ndarray,vec2:np.ndarray)->float:
        return np.linalg.norm(vec1-vec2)
    def similarity_search(query_embeddings:np.ndarray,
                         copus_embeddings:np.ndarray,
                         top_k:int=5)->List[int]:
        simularities=np.dot(query_embeddings,copus_embeddings)
        top_indices=np.argsort(simularities)[::-1][:top_k]
        return top_indices.to_list()
    def batch_search(query_embeddings:np.ndarray,
                     compus_embeddings:np.ndarray,
                     top_k:int=5)->List[List[int]]:
        all_result=[]
        for query in query_embeddings:
            results=SimilarityCalculator.similarity_search(query,compus_embeddings,top_k)
            all_result.append(results)
            return all_result
calculator = SimilarityCalculator()

# 假设我们有查询向量和语料库向量
#怎么把两个文件连起来？还有就是那32个批处理有问题！
query_vector = embeddings[0]  # 第一个文本的向量
corpus_vectors = embeddings    # 所有文本的向量

# 查找最相似的文本
similar_indices = calculator.similarity_search(query_vector, corpus_vectors)
print(f"最相似的文本索引: {similar_indices}")

# 计算具体相似度
for idx in similar_indices:
    similarity = calculator.cosine_similarity(query_vector, corpus_vectors[idx])
    print(f"与文本{idx}的相似度: {similarity:.4f}")
