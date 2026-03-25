print("CLEAN VERSION RUNNING")

import csv

from src.preprocessing import canonicalize
from src.feature_extraction import extract_structural_features, extract_role_features
from src.hll_manager import HLLManager
from src.monitoring import MonitoringEngine
from src.risk_engine import compute_risk
from src.decision_engine import decide


def main():

    hll_manager = HLLManager()
    monitor = MonitoringEngine(hll_manager)

    user_id = "user_1"

    # Create experiment results file
    file = open("experiment_results.csv", "w", newline="")
    writer = csv.writer(file)

    writer.writerow([
        "prompt",
        "structural_card",
        "role_card",
        "session_growth",
        "risk_score",
        "decision"
    ])

    while True:
        prompt = input("Enter prompt: ")

        clean_text = canonicalize(prompt)

        structural_features = extract_structural_features(clean_text)
        role_features = extract_role_features(clean_text)

        signals = monitor.process(user_id, structural_features, role_features)

        risk_score = compute_risk(signals)

        decision = decide(risk_score, prompt)

        print("\n--- DEBUG ---")
        print("Signals:", signals)
        print("Risk Score:", round(risk_score, 3))
        print("Decision:", decision)
        print("-------------\n")

        # Save experiment data
        writer.writerow([
            prompt,
            signals["structural_card"],
            signals["role_card"],
            signals["session_growth"],
            risk_score,
            decision
        ])

        file.flush()


if __name__ == "__main__":
    main()
