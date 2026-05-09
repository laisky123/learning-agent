import networkx as nx
import matplotlib.pyplot as plt
from langchain.chat_models import ChatOpenAI

class KnowledgeGraph:
    def __init__(self, model_name="gpt-4", temperature=0):
        self.chat_model = ChatOpenAI(model_name=model_name, temperature=temperature)
        self.graph = nx.DiGraph()
        self.node_colors = {}
        self.core_nodes = set()

    def generate_nodes_edges(self, text):
        prompt = f"""
        请从以下学习资料中提取知识节点及其关系，每条关系输出格式：
        节点A | 节点B | 主题 | 是否核心(True/False)
        学习资料：
        {text}
        """
        response = self.chat_model(prompt)
        nodes = set()
        edges = []
        node_topics = {}
        core_nodes = set()
        for line in response.content.splitlines():
            if "|" in line:
                parts = [p.strip() for p in line.split("|")]
                if len(parts) == 4:
                    a, b, topic, is_core = parts
                    nodes.update([a, b])
                    edges.append((a, b))
                    node_topics[a] = topic
                    node_topics[b] = topic
                    if is_core.lower() == "true":
                        core_nodes.update([a, b])
        self.node_colors = node_topics
        self.core_nodes = core_nodes
        return edges

    def build_graph(self, edges):
        self.graph.add_edges_from(edges)

    def visualize(self):
        plt.figure(figsize=(14,10))
        pos = nx.spring_layout(self.graph, seed=42)
        topics = list(set(self.node_colors.values()))
        color_map = {topic: plt.cm.tab20(i % 20) for i, topic in enumerate(topics)}
        node_color_list = []
        node_size_list = []
        for node in self.graph.nodes:
            topic = self.node_colors.get(node, "默认")
            color = color_map.get(topic, "skyblue")
            node_color_list.append(color)
            node_size_list.append(2500 if node in self.core_nodes else 1500)
        nx.draw(self.graph, pos,
                with_labels=True,
                node_color=node_color_list,
                node_size=node_size_list,
                font_size=10,
                font_weight="bold",
                arrowsize=20)
        plt.show()