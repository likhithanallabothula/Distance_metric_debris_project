import pandas as pd

# Read existing results
comparison = pd.read_csv("final_comparison.csv")
performance = pd.read_csv("performance_comparison.csv")

# Combine both result tables
summary = pd.merge(
    comparison,
    performance,
    on="Distance Metric"
)

# Save final summary
summary.to_csv("project_final_summary.csv", index=False)

print("\nPROJECT FINAL SUMMARY")
print("---------------------")
print(summary.to_string(index=False))

print("\nFINAL SUMMARY SAVED SUCCESSFULLY!")