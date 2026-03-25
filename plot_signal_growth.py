import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("experiment_results.csv")

plt.figure()

plt.plot(data["structural_card"], label="Structural Cardinality")
plt.plot(data["role_card"], label="Role Cardinality")
plt.plot(data["session_growth"], label="Session Growth")

plt.xlabel("Prompt Index")
plt.ylabel("Cardinality Estimate")
plt.title("HyperLogLog Signal Growth During Session")

plt.legend()

plt.savefig("signal_growth_graph.png")
plt.show()
