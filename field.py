from audit import audit
from pathlib import Path

if __name__ == "__main__":
    audit(sorted(Path("data/real").glob("*.jpg")), "results/archive")
    audit(sorted(Path("data/examples").glob("*.png")), "results/examples")
