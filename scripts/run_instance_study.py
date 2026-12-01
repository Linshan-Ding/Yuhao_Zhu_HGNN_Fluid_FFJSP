"""Single-instance convergence study; optional concurrency and --instance <fixed ID>."""
import _bootstrap
from scripts.pipeline import entry

if __name__ == "__main__":
    entry('all', study='instance')
