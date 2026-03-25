import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("experiment_results.csv")

plt.figure()

plt.plot(data["structural_card"], label="Structural Cardinality")
plt.plot(data["role_card"], label="Role Cardinality")
plt.plot(data["session_growth"], label="Session Growth")
plt.plot(data["risk_score"], label="Risk Score")

plt.xlabel("Prompt Index")
plt.ylabel("Signal Value")
plt.title("HyperLogLog LLM Intrusion Detection Signals")

plt.legend()

plt.show()
