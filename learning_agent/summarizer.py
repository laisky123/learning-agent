from langchain.chat_models import ChatOpenAI

class Summarizer:
    def __init__(self, model_name="gpt-4", temperature=0):
        self.chat_model = ChatOpenAI(model_name=model_name, temperature=temperature)
    
    def generate_summary(self, text):
        prompt = f"""
        请帮我对以下学习资料生成：
        1. 重点总结（列出核心概念）
        2. 复习提纲（分层级，方便快速回顾）
        学习资料如下：
        {text}
        """
        response = self.chat_model(prompt)
        return response.content