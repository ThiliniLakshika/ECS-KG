import matplotlib.pyplot as plt
import numpy as np

# Set font to Times New Roman
plt.rcParams["font.family"] = "Times New Roman"


# Data
models = ['BART', 'ASGARD', 'MultiBART-GAT', 'ECS-KG (ours)']
rouge_metrics = ['ROUGE-1', 'ROUGE-2', 'ROUGE-L']

scores = {
    'ROUGE-1': [44.16, 43.93, 35.74, 44.02],
    'ROUGE-2': [21.28, 20.37, 20.03, 21.00],
    'ROUGE-L': [40.90, 40.48, 35.44, 41.01]
}

markers = ['o', 's', 'D']  # Different markers for each metric
colors = ['b', 'g', 'r']  # Colors for each metric
adjustments = [0.5, -1.0, -1.0]  # Adjusted label positions

x = np.arange(len(models))  # X positions

plt.figure(figsize=(8, 5))

# Plot each ROUGE metric
for idx, (metric, values) in enumerate(scores.items()):
    plt.plot(x, values, marker=markers[idx], color=colors[idx], label=metric)
    
    # Annotate values with manual position adjustments
    for i, txt in enumerate(values):
        plt.text(x[i], values[i] + adjustments[idx], f"{txt:.2f}", 
                 ha='center', fontsize=10, fontweight='bold', color=colors[idx])

# Formatting the plot
plt.xticks(x, models, fontsize=12)  # Model names on x-axis
plt.xlabel('Models', fontsize=12)
plt.ylabel('ROUGE Score', fontsize=12)
plt.title('Model Performance on CNN/DailyMail', fontsize=14)
plt.legend(title="ROUGE Metrics")
plt.grid(True, axis='y')  # Enables only horizontal grid lines

# Show the plot
plt.show()
