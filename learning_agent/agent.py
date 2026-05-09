from langchain.chains import ConversationalRetrievalChain
from langchain.chat_models import ChatOpenAI

class LearningAgent:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.chat_model = ChatOpenAI(model_name="gpt-4", temperature=0)
        self.qa_chain = ConversationalRetrievalChain.from_llm(
            llm=self.chat_model,
            retriever=self.vectorstore.as_retriever(),
        )
        self.chat_history = []

    def ask(self, question):
        result = self.qa_chain({"question": question, "chat_history": self.chat_history})
        self.chat_history.append((question, result["answer"]))
        return result["answer"]