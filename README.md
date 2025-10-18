## **Lie Groups and Representation Learning: Learning Symmetry-Informed Neural Networks**

---

### **Overview**

This project explores how neural networks can *learn and exploit symmetry* — a core idea from **group theory** and **representation theory**.  
Specifically, we build and compare models that learn invariance and equivariance under **rotations** and **reflections**, leveraging the *dihedral group* \(D_N\).

The project demonstrates that encoding symmetry directly into a model’s architecture (rather than only using data augmentation) improves generalization and sample efficiency — especially when encountering transformations unseen during training.

---

### **Mathematical Foundation**

- **Group Theory:** Studies sets of transformations (e.g., rotations, reflections) that preserve structure.  
- **Representation Theory:** Describes how groups act linearly on vector spaces — the mathematical language for equivariant neural layers.  
- **Invariant Theory:** Focuses on features that remain unchanged under group actions.

In this project, we work with:
\[
D_N = \{ \text{rotations, reflections of an } N\text{-sided polygon} \}
\]
and build **dihedral-equivariant convolutional networks** that are provably invariant to transformations in \(D_N\).

---

### **Project Goals**

1. Implement and train:
   - **Baseline CNN** — standard convolutional model  
   - **Dihedral G-CNN** — group-equivariant CNN using the dihedral group \(D_N\)
2. Evaluate and visualize model performance on *rotated MNIST*.  
3. Compare sample efficiency, invariance, and generalization.  
4. Provide a foundation for future extensions to **SE(3)** (3D rotations) and **Lorentz** symmetries.

---

### **Dataset**

This project uses the **MNIST handwritten digit dataset** (LeCun et al., 1998),  
containing 70,000 grayscale images of digits (60,000 train / 10,000 test).  
We apply random **rotations** and **reflections** to create a *Rotated MNIST* variant,  
which challenges models to recognize digits independent of orientation.

- **Source:** [http://yann.lecun.com/exdb/mnist/](http://yann.lecun.com/exdb/mnist/)  
- **License:** Public Domain  
- **Accessed via:** `torchvision.datasets.MNIST`

---

### **Pipeline**

| Step | Script | Description | Output |
|------|---------|-------------|---------|
| **1. Collect Data** | `rotated_mnist.py` | Load and augment MNIST with random rotations/reflections | `data/raw/` |
| **2. Baseline Model** | `baseline_cnn.py` | Standard CNN for classification | - |
| **3. Equivariant Model** | `dihedral_gcnn.py` | \(D_N\)-equivariant G-CNN using *e2cnn* | - |
| **4. Training** | `train.py` | Train any model for specified epochs | Metrics printed |
| **5. Visualization** | `visualize.py`, `compare_models.py` | Plot accuracy/loss curves and compare models | `experiments/logs/*.png` |

---

### **Results Summary**

#### **Training Results**

| Model | Invariance Type | Final Accuracy | Notes |
|--------|------------------|----------------|-------|
| Baseline CNN | None | ~97% | Performs well on upright digits |
| Dihedral G-CNN | Rotations + Reflections | ~98–99% | More stable on rotated digits |

The **Dihedral G-CNN** achieves comparable or better accuracy with fewer epochs and shows stronger robustness to large rotations, validating its built-in rotational symmetry.

---

### **Visualization**

**Comparison Accuracy Curve**

![](experiments/logs/comparison_accuracy.png)

**Comparison Loss Curve**

![](experiments/logs/comparison_loss.png)

The equivariant model converges faster and generalizes better to rotated test samples.

---

### **Technologies Used**

- **Python 3.11**
- **PyTorch** — core deep learning framework  
- **e2cnn** — 2D group-equivariant convolution library  
- **Torchvision** — dataset utilities (MNIST)  
- **Matplotlib, Pandas** — visualization and logging  

---

### **Summary**
*  Encoding symmetry directly in model structure leads to better data efficiency and generalization.
*  Group-equivariant networks unify mathematical symmetry and representation learning.
*  This project bridges abstract algebra and machine learning practice, offering a strong demonstration of theory-driven model design.

---

### **References**
*  Cohen, T.S. & Welling, M. (2016). Group Equivariant Convolutional Networks.
*  Weiler, M. & Cesa, G. (2019). General E(2)-Equivariant Steerable CNNs.
*  Kondor, R. & Trivedi, S. (2018). On the Generalization of Equivariance and Convolution in Neural Networks.