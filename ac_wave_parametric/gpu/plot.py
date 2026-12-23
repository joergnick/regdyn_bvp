import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import plots

# corner_convergence_gn10.(pdf|png) next to the summary; dotted: at most 5 iterations (results/corner_convergence_gn5.jsonl). usage: python plot.py <out>/summary.jsonl
if __name__ == "__main__":
    file = os.path.abspath(sys.argv[1])
    plots.FOLDER = os.path.dirname(file)
    plots.style()
    plots.corner_convergence_plot([file, os.path.join(plots.HERE, "results", "corner_convergence_gn5.jsonl")], "corner_convergence_gn10", main="gn10")
