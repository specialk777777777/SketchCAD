"""A band with a centre stone in prongs and two flush side stones, from the
ring example's drawings. Writes the project next to its drawings:

    python examples/make_stone_ring.py examples/stones
    python -m sketchcad build examples/stones/stones.sketchcad.json -o ring.3mf -o ring.html -o ring.pdf --match
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sketchcad.model import Project, Step, Stone  # noqa: E402


def main(out):
    import subprocess
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_ring_example.py"), out],
                   check=True)
    pr = Project.load(os.path.join(out, "ring.sketchcad.json"))
    pr.steps.append(Step("Centre stone", stone=Stone(length=5.0, setting="prong", prongs=6)))
    pr.steps.append(Step("Side stones", stone=Stone(length=1.4, gem="sapphire", setting="flush"),
                         rotate=[0.0, 40.0, 0.0], repeat="mirror X"))
    path = os.path.join(out, "stones.sketchcad.json")
    pr.save(path)
    return path


if __name__ == "__main__":
    print(main(sys.argv[1] if len(sys.argv) > 1 else "examples/stones"))
