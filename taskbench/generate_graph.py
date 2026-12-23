import json
from pathlib import Path

import click


def write_graph(tool_file, graph):
    source = Path(tool_file)
    # Keep the legacy tools.json -> graph.json convention without rewriting directories.
    name = source.name.replace("tools", "graph") if "tools" in source.name else "graph_desc.json"
    output = source.with_name(name)
    if output.exists() and output.samefile(source):
        raise click.ClickException("Graph output would overwrite the tool description.")
    with output.open("w") as f:
        json.dump(graph, f, indent=2)


def generate_graph_resource(tool_file):
    with open(tool_file) as f:
        data = json.load(f)
    data = data["nodes"]
    assert "input-type" in data[0] and "output-type" in data[0], "Input and output types are not defined"
    nodes = []
    for i in range(len(data)):
        nodes.append({"id": data[i]["id"], "desc": data[i]["desc"], "input-type": data[i]["input-type"], "output-type": data[i]["output-type"]})
    links = []
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j:
                if len(set(nodes[i]["output-type"]).intersection(set(nodes[j]["input-type"]))) > 0:
                    links.append({"source": nodes[i]["id"], "target": nodes[j]["id"], "type": list(set(nodes[i]["output-type"]).intersection(set(nodes[j]["input-type"])))[0]})
    graph = {"nodes": nodes, "links": links}
    write_graph(tool_file, graph)

def generate_graph_temporal(tool_file):
    with open(tool_file) as f:
        data = json.load(f)
    nodes = []
    data = data["nodes"]
    if "parameters" not in data[0] and "input-type" not in data[0]:
        for i in range(len(data)):
            nodes.append({"id": data[i]["id"], "desc": data[i]["desc"]})
    elif "input-type" not in data[0]:
        for i in range(len(data)):
            nodes.append({"id": data[i]["id"], "desc": data[i]["desc"], "parameters": data[i]["parameters"]})
    else:
        for i in range(len(data)):
            nodes.append({"id": data[i]["id"], "desc": data[i]["desc"], "parameters": data[i]["parameters"], "input-type": data[i]["input-type"], "output-type": data[i]["output-type"]})
    links = []
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j:
                links.append({"source": nodes[i]["id"], "target": nodes[j]["id"], "type": "complete"})
    graph = {"nodes": nodes, "links": links}
    write_graph(tool_file, graph)

@click.command()
@click.option('--data_dir')
@click.option('--tool_desc', default=None, help='Path to the tool description file')
@click.option('--dependency_type', default='resource', help='Type of graph to generate')
def generate_graph(tool_desc, data_dir, dependency_type):
    if tool_desc:
        tool_file = tool_desc
    elif data_dir:
        tool_file = Path(data_dir) / "tool_desc.json"
    else:
        raise click.UsageError("Specify --tool_desc or --data_dir.")
    if dependency_type == "temporal":
        generate_graph_temporal(tool_file)
    elif dependency_type == "resource":
        generate_graph_resource(tool_file)
    else:
        print("Type not supported")

if __name__ == "__main__":
    generate_graph()