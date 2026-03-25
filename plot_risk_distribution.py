import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("experiment_results.csv")

plt.figure()

plt.hist(data["risk_score"], bins=10)

plt.xlabel("Risk Score")
plt.ylabel("Frequency")
plt.title("Distribution of Risk Scores")

plt.savefig("risk_distribution_histogram.png")
plt.show()
