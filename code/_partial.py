"""Load the definitions of an analysis script up to a marker, so that a check can reuse its data and functions
without running the whole analysis."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_until(script, marker):
    path = os.path.join(HERE, script)
    src = open(path, encoding='utf-8').read()
    ns = {'__name__': 'partial', '__file__': path}
    exec(compile(src[:src.index(marker)], path, 'exec'), ns)
    return ns
