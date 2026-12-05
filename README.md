# 🫁 AI-Assisted Tuberculosis (TB) Screening Assistant

An AI-assisted chest X-ray screening prototype designed to identify normal and abnormal radiographic patterns that may be consistent with pulmonary tuberculosis (TB).

The **TB Screening Assistant** uses Deep Learning and computer vision to analyze frontal chest X-ray images and provide preliminary screening predictions.

Built using **Python, Streamlit, and PyTorch**, the application is powered by a fine-tuned DenseNet-121 binary classification model. It aims to explore how AI-assisted screening can improve accessibility to preliminary screening workflows, particularly in areas with limited internet connectivity.

---

## 🚀 Live Application

**Try our application online:**

🌐 **[Launch TB Screening Assistant](https://tb-screening-assistant-cwhupnhfsttrbvmdt4l64t.streamlit.app/)**

Users can upload a frontal chest X-ray image and view the model's predicted classification along with its confidence score.

---

## ✨ Key Features

- AI-assisted chest X-ray image classification.
- Deep Learning-based DenseNet-121 architecture.
- Binary classification of normal and abnormal radiographic patterns.
- Simple and user-friendly Streamlit interface.
- Image upload support for PNG, JPG, and JPEG formats.
- Online deployment through Streamlit Community Cloud.
- Local execution capability for low-connectivity environments.

---

## 🧠 Architecture & Technical Specifications

| Component | Description |
|---|---|
| Classification Model | DenseNet-121 |
| Model Type | Binary Classification |
| Target Classes | Normal and Abnormal |
| Input Modality | Frontal Chest X-ray (PA View) |
| Accepted Formats | PNG, JPG, JPEG |
| Image Size | 224 × 224 pixels |
| Preprocessing | Bicubic interpolation and ImageNet normalization |
| Deep Learning Framework | PyTorch |
| Application Framework | Streamlit |
| Programming Language | Python |
| Inference | CPU or CUDA, depending on availability |

### Classification Labels

- `0` – Normal-pattern classification
- `1` – Abnormal-pattern classification (TB-consistent pattern)

### Image Preprocessing

Images are resized to 224 × 224 pixels and normalized using ImageNet statistics.

**Mean:** `[0.485, 0.456, 0.406]`

**Standard Deviation:** `[0.229, 0.224, 0.225]`

---

## 🛠️ Technologies Used

- Python
- PyTorch
- DenseNet-121
- Streamlit
- NumPy
- Pillow (PIL)

---

## 📂 Repository Structure

```text
TB-Screening-Assistant/
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── densenet121_combined_best.pth
├── TB_Screening_Model.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

### File Description

- `app.py` – Main Streamlit application and model inference logic.
- `densenet121_combined_best.pth` – Trained DenseNet-121 model checkpoint.
- `TB_Screening_Model.ipynb` – Model development and evaluation notebook.
- `requirements.txt` – Required Python dependencies.
- `.streamlit/config.toml` – Streamlit interface configuration.
- `.gitignore` – Specifies files excluded from version control.

---

## 💻 Local Setup & Execution

The application supports local execution, allowing users to run the screening interface directly on their computers.

### Step 1: Clone the Repository

```bash
git clone https://github.com/SnehaNaik-web/TB-Screening-Assistant.git
cd TB-Screening-Assistant
```

### Step 2: Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser, usually at:

```text
http://localhost:8501
```

---

## 🌐 Online & Offline Accessibility

The TB Screening Assistant provides two execution options.

### 1. Online Access

Users can access the deployed application through Streamlit Community Cloud without installing the project locally.

**[Launch Live Application](https://tb-screening-assistant-cwhupnhfsttrbvmdt4l64t.streamlit.app/)**

### 2. Local / Offline Access

The application can be executed locally using the trained model checkpoint and installed Python dependencies.

Once the repository, model file, and dependencies have been downloaded and configured, local inference can be performed without an active internet connection, provided the application does not depend on external online resources.

This approach aims to support preliminary screening workflows in low-connectivity environments.

**Note:** Initial repository cloning and dependency installation generally require internet access. Offline execution should be tested after setup.

---

## ☁️ Deployment – Streamlit Community Cloud

The project is deployed using Streamlit Community Cloud.

To deploy another instance:

1. Push the project repository to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select **Create app**.
4. Choose the GitHub repository.
5. Select the `main` branch.
6. Set the main file path to `app.py`.
7. Click **Deploy**.

The trained model checkpoint is approximately 27.1 MB, below GitHub's 100 MB individual file limit.

---

## 📊 Dataset & Model Evaluation

The model was developed using publicly available chest X-ray datasets:

- Shenzhen Chest X-ray Dataset
- Montgomery County Chest X-ray Dataset

The combined dataset contains 800 images, divided into training, validation, and test subsets.

### Preliminary Evaluation Results

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 84.17% |
| Macro F1-Score | 0.8417 |
| ROC-AUC | 0.9341 |

These results reflect evaluation on the project's held-out test split. They should not be interpreted as evidence of clinical performance or independent external validation.

---

## 👥 Project Team

This project was developed collaboratively by a team of four students from **NMAM Institute of Technology, Nitte**.

### Team Members

1. **Sneha S. Naik**
2. **Sinchana**
3. **Diya D. Poojari**
4. **Bhagyashree**

---

## 🎯 Project Background

**Institution:** NMAM Institute of Technology, Nitte

**Development Context:** DevHack 2026 – Problem Statement 3.1

The project explores the application of Artificial Intelligence and Deep Learning in preliminary tuberculosis screening using chest X-ray images.

It aims to investigate how AI-assisted image classification can contribute to more accessible screening workflows, particularly in low-connectivity settings.

---

## ⚠️ Research Prototype Notice & Clinical Disclaimer

This application is an experimental artificial intelligence screening prototype developed for research, benchmarking, and investigational evaluation.

- It identifies normal and abnormal patterns in chest X-ray images.
- An abnormal-pattern prediction does not confirm tuberculosis.
- A normal-pattern prediction does not reliably rule out tuberculosis.
- The displayed confidence score represents the model's confidence in its predicted class, not the probability that a patient has TB.
- The application is not FDA-cleared, CE-marked, or clinically certified as a medical diagnostic device.
- It must not be used as the sole basis for diagnosis, treatment decisions, or clinical directives.

This project is intended for educational and research purposes only and is not a substitute for professional medical evaluation.

---

## 🔗 Project Links

**GitHub Repository:**

[TB Screening Assistant – Source Code](https://github.com/SnehaNaik-web/TB-Screening-Assistant)

**Live Demo:**

[Try the TB Screening Assistant](https://tb-screening-assistant-cwhupnhfsttrbvmdt4l64t.streamlit.app/)

---

*Developed collaboratively by the project team at NMAM Institute of Technology, Nitte.*
