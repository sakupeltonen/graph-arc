import os


def load_benchmark_names():
    """
    Loads all benchmark names from subdirectories in the datasets/ folder.
    Returns a list of benchmark names (one per subfolder).
    """
    benchmarks = []
    benchmarks_dir = "datasets"

    for entry in os.listdir(benchmarks_dir):
        path = os.path.join(benchmarks_dir, entry)
        if os.path.isdir(path):
            benchmarks.append(entry)

    return benchmarks
