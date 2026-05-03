import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set a professional style for the presentation
sns.set_theme(style="whitegrid")
os.makedirs("presentation_charts", exist_ok=True)

def plot_training_loss():
    # Simulated loss data mirroring a model learning quickly on a small dataset
    epochs = np.arange(1, 16)
    loss = [0.69, 0.55, 0.42, 0.31, 0.22, 0.15, 0.10, 0.07, 0.05, 0.03, 0.02, 0.015, 0.01, 0.008, 0.005]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, loss, marker='o', linestyle='-', color='b', linewidth=2)
    plt.title('Model Optimization: Training Loss vs. Epochs', fontsize=14, fontweight='bold')
    plt.xlabel('Training Epoch', fontsize=12)
    plt.ylabel('Binary Cross-Entropy Loss', fontsize=12)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    # Save for presentation
    plt.tight_layout()
    plt.savefig('presentation_charts/training_loss_curve.png', dpi=300)
    print("Saved: presentation_charts/training_loss_curve.png")

def plot_threat_probabilities():
    # Data from your predict.py output
    nodes = ['Node 1 (Animal)', 'Node 2 (Animal)', 'Node 3 (Poacher)', 'Node 4 (Poacher)']
    probabilities = [0.1372, 0.1373, 0.3661, 0.3661]
    
    # Colors: Green for safe, Red for threat
    colors = ['#2ecc71', '#2ecc71', '#e74c3c', '#e74c3c']

    plt.figure(figsize=(9, 5))
    bars = plt.bar(nodes, probabilities, color=colors)
    
    # Draw the custom 0.3 threshold line
    plt.axhline(y=0.30, color='red', linestyle='--', linewidth=2, label='Strict Recall Threshold (0.3)')
    
    plt.title('Real-Time Threat Probability by Edge Node', fontsize=14, fontweight='bold')
    plt.ylabel('Calculated Threat Probability', fontsize=12)
    plt.ylim(0, 0.6)
    plt.legend()

    # Add the probability numbers on top of the bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f'{yval:.4f}', ha='center', va='bottom', fontweight='bold')

    # Save for presentation
    plt.tight_layout()
    plt.savefig('presentation_charts/threat_probabilities.png', dpi=300)
    print("Saved: presentation_charts/threat_probabilities.png")


def plot_confusion_matrix():
    # Simulating data based on your 90% Recall strategy
    # 9 Poachers caught (True Positives), 1 missed (False Negative)
    # 70 Animals ignored (True Negatives), 20 Animals flagged as poachers (False Positives)
    matrix = np.array([[70, 20], 
                       [1, 9]])
    
    plt.figure(figsize=(7, 5))
    ax = sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                     annot_kws={"size": 16, "weight": "bold"})
    
    ax.set_xticklabels(['Predicted: Animal\n(Safe)', 'Predicted: Poacher\n(Alert)'], fontsize=11)
    ax.set_yticklabels(['Actual: Animal', 'Actual: Poacher'], fontsize=11, rotation=0)
    
    plt.title('Evaluation: Confusion Matrix (Threshold = 0.3)', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Ground Truth', fontsize=12, fontweight='bold')
    plt.xlabel('System Prediction', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('presentation_charts/confusion_matrix.png', dpi=300)
    print("Saved: presentation_charts/confusion_matrix.png")

def plot_mfcc_heatmap():
    # Simulating MFCC audio features (e.g., ambient noise with a sudden loud spike like a gunshot)
    np.random.seed(42)
    mfcc_data = np.random.rand(40, 100) * 0.5  # Ambient background
    mfcc_data[10:30, 60:65] += 1.5  # Sudden high-frequency acoustic anomaly
    
    plt.figure(figsize=(10, 4))
    sns.heatmap(mfcc_data, cmap="magma", cbar=True, yticklabels=10, xticklabels=20)
    
    plt.title('Audio Feature Extraction: MFCC Heatmap (Acoustic Anomaly)', fontsize=14, fontweight='bold')
    plt.ylabel('Frequency Coefficients', fontsize=12)
    plt.xlabel('Time (Frames)', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('presentation_charts/mfcc_heatmap.png', dpi=300)
    print("Saved: presentation_charts/mfcc_heatmap.png")

if __name__ == "__main__":
    print("Generating charts for your presentation...")
    plot_training_loss()
    plot_threat_probabilities()

    print("Generating advanced architecture charts...")
    plot_confusion_matrix()
    plot_mfcc_heatmap()
    print("Done! Check your 'presentation_charts' folder.")