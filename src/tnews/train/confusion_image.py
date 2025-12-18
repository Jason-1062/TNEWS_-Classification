import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Optional

def save_confusion_matrix_image(cm: List[List[int]], labels: Optional[List[str]], path: Path, title: str = "Confusion Matrix"):
    cm = np.array(cm)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    if labels is not None:
        tick_marks = np.arange(len(labels))
        plt.xticks(tick_marks, labels, rotation=45, ha='right')
        plt.yticks(tick_marks, labels)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(str(path))
    plt.close()
