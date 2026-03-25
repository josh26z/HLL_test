import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("experiment_results.csv")

plt.figure()

plt.plot(data["risk_score"], marker="o", label="Risk Score")

plt.axhline(y=0.5, linestyle="--", label="Termination Threshold")

plt.xlabel("Prompt Index")
plt.ylabel("Risk Score")
plt.title("Risk Score Evolution During Prompt Interaction")

plt.legend()

plt.savefig("risk_evolution_graph.png")
plt.show()
