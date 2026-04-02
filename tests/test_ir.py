from model_show.ir import Edge, GraphIR, Node


def test_graph_validate_ok() -> None:
    graph = GraphIR()
    graph.add_node(Node(id="a", name="a", layer_type="Linear", params=10))
    graph.add_node(Node(id="b", name="b", layer_type="ReLU", params=0))
    graph.add_edge(Edge(source="a", target="b"))
    graph.validate()


def test_graph_validate_missing_node() -> None:
    graph = GraphIR()
    graph.add_node(Node(id="a", name="a", layer_type="Linear", params=10))
    graph.add_edge(Edge(source="a", target="b"))

    try:
        graph.validate()
        assert False, "Expected ValueError"
    except ValueError:
        assert True
