# Food-101 Image Classification with Transfer Learning

A deep learning image classification project using **PyTorch** and an **ImageNet-pretrained ResNet-18** to classify a 15-category subset of the Food-101 dataset.

The project explores a structured transfer learning workflow that progresses from feature extraction to selective fine-tuning and automated hyperparameter optimization with **Weights & Biases (W&B)**.

## Project Overview

Training convolutional neural networks from scratch can require large amounts of labeled data and significant computational resources. Transfer learning provides an alternative by adapting features learned from a large source dataset to a new classification task.

For this project, we used a **ResNet-18 model pretrained on ImageNet** and adapted it to classify food images from the **Food-101 dataset**.

The project was completed in three phases:

1. **Feature Extraction** — freeze the pretrained ResNet-18 backbone and train a new classifier.
2. **Fine-Tuning** — unfreeze deeper layers to learn more task-specific visual features.
3. **Hyperparameter Optimization** — use W&B sweeps to systematically explore model configurations.

---

## Dataset

The project uses the **Food-101 dataset**, which contains images from **101 food categories**.

The dataset was accessed programmatically in **Google Colab using Torchvision's `Food101` dataset class**, eliminating the need to manually download and manage the dataset files.

To reduce computational requirements while maintaining a meaningful multiclass classification problem, a reproducible random subset of **15 classes** was selected.

Random seeds were set for Python, NumPy, and PyTorch so that the same class subset was used consistently across experiments.

### Preprocessing

Images were prepared for ResNet-18 using:

- Image resizing to **224 × 224 pixels**
- Tensor conversion
- Normalization using mean and standard deviation values of `[0.5, 0.5, 0.5]`
- PyTorch `DataLoader` objects for batched training and evaluation

Dataset information and sample images were also logged to **Weights & Biases** for experiment tracking and reproducibility.

---

## Model Architecture

The project uses **ResNet-18 pretrained on ImageNet** as the base convolutional neural network.

The original classification layer was replaced with a new fully connected layer designed for the project's **15 output classes**.

```text
Food-101 Images
       │
       ▼
Pretrained ResNet-18
       │
       ├── Early convolutional layers
       ├── Layer1
       ├── Layer2
       ├── Layer3
       └── Layer4
       │
       ▼
New Fully Connected Layer
       │
       ▼
15 Food Classes

```

Transfer learning allowed the model to reuse general visual features learned from ImageNet while progressively adapting deeper layers to the Food-101 classification task.

---

## Training Strategy

### Phase 1 — Feature Extraction

The first phase established a transfer-learning baseline.

- Loaded an ImageNet-pretrained **ResNet-18**
- Replaced the original fully connected layer with a **15-class classifier**
- Froze the pretrained backbone
- Trained only the new fully connected layer
- Compared multiple hyperparameter configurations
- Tracked training and evaluation metrics with W&B

This phase tested how effectively the pretrained ImageNet features could transfer to food classification without modifying the convolutional backbone.

### Phase 2 — Fine-Tuning

The best checkpoint from Phase 1 was used as the starting point for selective fine-tuning.

During this phase:

- Earlier ResNet layers remained frozen
- **Layer4 was unfrozen**
- The new fully connected layer remained trainable
- Different learning rates were used for the pretrained Layer4 and classifier
- Multiple optimizer and hyperparameter configurations were evaluated

Using a lower learning rate for Layer4 helped preserve useful pretrained features while allowing the deeper network to adapt to Food-101.

### Phase 3 — Hyperparameter Optimization

The final phase expanded experimentation using **Weights & Biases sweeps**.

Random sweeps were used to evaluate combinations of:

- Optimizer
- Learning rate
- Weight decay
- Batch size
- Activation function
- Training duration

Each sweep automatically trained and evaluated different configurations, making it possible to compare experiments systematically and identify stronger combinations without relying entirely on manual tuning.

---

## Hyperparameter Exploration

The project explored the following configurations:

| Hyperparameter       | Values Explored           |
| -------------------- | ------------------------- |
| Optimizer            | Adam, AdamW, RMSprop, SGD |
| FC Learning Rate     | 0.001, 0.0005, 0.0003     |
| Layer4 Learning Rate | 0.0001, 0.00005           |
| Batch Size           | 32, 64                    |
| Epochs               | 5, 10, 15, 20             |
| Weight Decay         | 0, 0.0001, 0.0005         |
| Activation           | ReLU, LeakyReLU           |

Separate learning rates were used during fine-tuning so that the pretrained convolutional layers could be updated more conservatively than the newly initialized classifier.

---

## Experiment Tracking with Weights & Biases

**Weights & Biases (W&B)** was used throughout the project to support systematic experimentation and reproducibility.

Each run tracked:

- Dataset configuration
- Model architecture and parameters
- Hyperparameters
- Training and evaluation metrics
- Accuracy
- Macro F1-score
- Confusion matrices
- Best-performing metrics
- Model checkpoints and artifacts

Saving model artifacts also allowed successful checkpoints to be reused in later phases instead of retraining models from the beginning.

---

## Results

The experiments demonstrated that progressively fine-tuning the pretrained network improved its ability to adapt to the Food-101 classification task.

### Best Observed Performance

**Best classification accuracy: 91.55%**

The experiments also tracked **macro F1-score** to evaluate performance across the multiclass problem.

### Key Finding

One of the clearest findings was the benefit of **selective fine-tuning**.

When only the final fully connected layer was trained, the model depended almost entirely on generic ImageNet features. This produced a useful baseline but limited the model's ability to adapt to the visual characteristics of the selected food categories.

After **Layer4 was unfrozen**, the model was able to learn more task-specific representations and better distinguish between visually similar food classes.

This resulted in improvements in both **accuracy and macro F1-score**.

---

## Challenges

### Fine-Grained Image Classification

Even with the dataset reduced to 15 classes, Food-101 remained a challenging classification problem because many food categories share similar visual characteristics.

Distinguishing between these classes required the model to learn more task-specific patterns than the original ImageNet features alone could provide.

### Computational Constraints

Training was performed using **Google Colab with T4 GPUs**.

GPU memory and runtime limitations affected experimentation, particularly when:

- Increasing batch sizes
- Fine-tuning additional model layers
- Running longer training sessions
- Testing many hyperparameter combinations

Batch sizes and data loading were adjusted to work within the available resources.

### Hyperparameter Tuning

Manual experimentation became increasingly time-consuming as the number of possible configurations grew.

Introducing **W&B sweeps** automated much of this process and made it easier to compare configurations consistently.

---

## Repository Structure

```text
.
├── TransferLearning_Part1.ipynb
├── TransferLearning_Part2.ipynb
├── TransferLearning_Part3.ipynb
├── Assignment Report.pdf
├── Assignment6_presentation_1.pptx
├── .gitignore
└── README.md
```

### Notebooks

**`TransferLearning_Part1.ipynb`**

Feature extraction using a frozen ResNet-18 backbone and newly trained classifier.

**`TransferLearning_Part2.ipynb`**

Selective fine-tuning of Layer4 and the fully connected classifier.

**`TransferLearning_Part3.ipynb`**

Automated hyperparameter experimentation and model optimization using W&B sweeps.

---

## Technologies

- **Python**
- **PyTorch**
- **Torchvision**
- **ResNet-18**
- **Transfer Learning**
- **Convolutional Neural Networks (CNNs)**
- **Weights & Biases (W&B)**
- **Google Colab**
- **CUDA / GPU Training**
- **NumPy**
- **Matplotlib**

---

## Key Takeaways

This project demonstrates several important deep learning concepts:

- Applying pretrained CNNs to new computer vision tasks
- Feature extraction with frozen network layers
- Selective fine-tuning of deeper convolutional layers
- Using different learning rates for pretrained and newly initialized parameters
- Multiclass image classification
- Systematic hyperparameter optimization
- Experiment tracking and model artifact management
- Working within practical GPU memory and runtime constraints

The experiments showed that transfer learning can achieve strong performance without training a large convolutional network entirely from scratch, while selective fine-tuning allows pretrained representations to become better specialized for the target dataset.

---

## Future Improvements

Potential extensions include:

- Expanding classification from 15 categories to the full **101-class Food-101 dataset**
- Comparing ResNet-18 with deeper architectures such as **ResNet-50** or **ResNet-101**
- Evaluating additional pretrained CNN architectures
- Exploring additional data augmentation strategies
- Expanding automated hyperparameter optimization
- Analyzing per-class performance to identify difficult food categories
- Investigating model explainability techniques to visualize which image regions influence predictions

---

## Team & Contributions

This project was developed collaboratively by the **Guardians of the Galaxy** team as part of coursework at the **University of South Florida**. Each team member took primary responsibility for one phase of the transfer learning workflow, with each phase building on the results of the previous stage.

- **Prince Praveen — Part 1: Feature Extraction**
  - Implemented the initial transfer learning workflow using an ImageNet-pretrained ResNet-18
  - Replaced the original fully connected layer with a 15-class classifier
  - Established the baseline by freezing the pretrained backbone and training the new classifier
  - Conducted initial hyperparameter experiments and model evaluation

- **Kathryn Burkhart — Part 2: Selective Fine-Tuning**
  - Extended the best-performing Part 1 model through selective fine-tuning
  - Unfroze ResNet-18's Layer4 while keeping earlier pretrained layers frozen
  - Fine-tuned Layer4 and the fully connected classifier using separate learning rates
  - Conducted and evaluated multiple fine-tuning configurations to improve model performance

- **Debjani Sarma — Part 3: Hyperparameter Optimization**
  - Extended the fine-tuned model through automated hyperparameter experimentation
  - Implemented Weights & Biases sweeps to systematically evaluate model configurations
  - Explored optimizer, learning rate, weight decay, batch size, and activation-function combinations
  - Compared experiment results to identify stronger model configurations

### Collaborative Workflow

Although each team member led a different phase, the project followed a shared iterative workflow in which model checkpoints and experiment results were carried forward between phases. Weights & Biases was used to track experiments and version model artifacts, allowing each stage to build reproducibly on the work completed in the previous phase.

## Disclaimer

This repository represents an academic deep learning project intended for educational and portfolio purposes.
