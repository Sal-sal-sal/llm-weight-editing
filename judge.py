"""Run pure model functions with restricted builtins in a timed subprocess."""
import ast
import builtins
import json
import re
import resource
import sys


def check(task, response):
    if task["kind"] == "reasoning":
        numbers = re.findall(r"-?\d+", response.strip())
        return bool(numbers) and int(numbers[-1]) == task["answer"]
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response, flags=re.S)
    source = "\n".join(blocks) if blocks else response
    tree = ast.parse(source.strip())
    if not all(isinstance(node, ast.FunctionDef) for node in tree.body):
        raise ValueError("Only function definitions are accepted")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError("Unsupported syntax")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Private attributes are not accepted")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Private names are not accepted")
    names = ("abs all any bool dict enumerate filter float frozenset int isinstance iter "
             "len list map max min next pow range reversed round set slice sorted str sum "
             "tuple zip Exception ValueError TypeError IndexError KeyError object")
    scope = {"__builtins__": {name: getattr(builtins, name) for name in names.split()}}
    exec(compile(tree, "<model-output>", "exec"), scope)
    function = scope[task["function"]]
    return all(function(*args) == expected for args, expected in task["cases"])


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    try:
        item = json.load(sys.stdin)
        print(json.dumps({"passed": check(item["task"], item["response"])}))
    except Exception as error:
        print(json.dumps({"passed": False, "error": type(error).__name__ + ": " + str(error)}))
