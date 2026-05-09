import os
from dotenv import load_dotenv
from utils import load_course_notes, split_text, create_vectorstore
from agent import LearningAgent
from summarizer import Summarizer
from knowledge_graph import KnowledgeGraph

load_dotenv()

def main():
    course_file = "data/courses/sample_course.txt"
    text = load_course_notes(course_file)

    chunks = split_text(text)

    vectorstore = create_vectorstore(chunks)
    agent = LearningAgent(vectorstore)

    summarizer = Summarizer()
    summary = summarizer.generate_summary(text)
    print("\n=== 重点总结与复习提纲 ===")
    print(summary)

    kg = KnowledgeGraph()
    edges = kg.generate_nodes_edges(text)
    kg.build_graph(edges)
    print("\n=== 知识图谱可视化（主题分类+核心高亮） ===")
    kg.visualize()

    print("\n=== 学习资料整理 Agent 已启动！输入 'exit' 退出 ===")
    while True:
        query = input("\n你想问什么？\n> ")
        if query.lower() in ["exit", "quit"]:
            break
        answer = agent.ask(query)
        print("\nAgent 回答:", answer)

if __name__ == "__main__":
    main()