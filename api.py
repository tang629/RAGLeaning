from openai import OpenAI 
from env import key
class LLM:
    def __init__(self,key:str):
        self.client=OpenAI(api_key=key,
                    base_url="https://llm-pool-common.nlp.yuntingai.com")
    def generate(self,prompt:str,temperature:float=0,max_tokens:int=1700,is_show:bool=True)->str:    
        response=self.client.chat.completions.create(
        model="qwen-plus", 
        messages=[
        {"role": "system", "content": "你是一个有用的帮手"},
        {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True
        )
        result=""
        for chunk in response:
            if chunk.choices[0].delta.content:
                result+=chunk.choices[0].delta.content
                if is_show:
                    print(chunk.choices[0].delta.content, end="", flush=True)
        return result
