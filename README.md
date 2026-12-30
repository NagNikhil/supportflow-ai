# SupportFlow AI — Customer Support Ticket Classifier

An AI-powered customer support ticket classification project using Machine Learning and Natural Language Processing (NLP).

## Project Overview

This project automatically classifies customer support tickets into categories:
- **Billing**
- **Account**
- **Refund**
- **Technical**

The goal is to reduce manual ticket sorting, improve response times, and increase customer satisfaction.

## Business Problem

Customer support teams receive a large number of tickets every day. Manually sorting and assigning tickets can:
- Take significant time
- Cause response delays
- Increase operational costs
- Reduce customer satisfaction

## Project Objectives

- Automatically classify customer tickets
- Improve ticket routing accuracy
- Reduce response time
- Demonstrate an end-to-end AI engineering workflow

## Project Structure

```text
SupportFlow AI/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── support_tickets_sample.csv             # Labeled ticket dataset (20 samples)
│   └── reference/
│       ├── use_case_canvas_template.csv           # Blank AI use-case canvas template
│       └── workplace_ai_process_examples.csv      # Reference process-to-AI mappings
│
├── docs/
│   └── supportflow_use_case_canvas.csv            # Completed AI use-case canvas
│
├── notebooks/
│   ├── 00_ai_engineering_landscape.ipynb          # Problem scoping & AI mapping
│   └── 01_ticket_classification_baseline.ipynb    # TF-IDF + Logistic Regression baseline
│
└── outputs/                                       # Generated artifacts (ignored by git)
```

## Technologies Used

- Python 3.12+
- Pandas
- Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `Pipeline`)
- Jupyter Notebook

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/NagNikhil/supportflow-ai.git
   cd supportflow-ai
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook
   ```
   Open `notebooks/01_ticket_classification_baseline.ipynb` and run all cells.

## Machine Learning Workflow

1. Load Dataset (`data/raw/support_tickets_sample.csv`)
2. Stratified Train/Test Split (`test_size=0.2`, `stratify=y`)
3. Text Vectorization (`TfidfVectorizer`) & Model Training (`LogisticRegression`) via `Pipeline`
4. Prediction & Evaluation (Accuracy, Precision, Recall, F1-score)
5. Single-Ticket Inference Test

## Dataset

Sample rows from `data/raw/support_tickets_sample.csv`:

| Ticket | Category |
|---|---|
| I was charged twice for my subscription | Billing |
| My account is locked | Account |
| I want a refund | Refund |
| The website is not loading | Technical |

## Example Prediction

Input:
```python
"I cannot access my account"
```

Output:
```text
Predicted Category: Account
```

## AI Engineering Components

| Component | Description |
|---|---|
| Data | Customer support messages (`data/raw/support_tickets_sample.csv`) |
| Model | `TfidfVectorizer` + `LogisticRegression` pipeline |
| Interface | Support dashboard (planned) |
| Evaluation | Accuracy & classification report (Precision, Recall, F1) |
| Deployment | Cloud API (planned) |

## Risks and Ethical Concerns

- Incorrect predictions / misrouted tickets
- Biased or limited training data
- Customer privacy concerns

### Mitigation
- Human-in-the-loop review
- Regular retraining with expanded, balanced datasets
- Data anonymization

## Future Improvements

- Expand dataset size and balance across categories
- Chatbot integration
- Multilingual support
- Sentiment analysis
- Deep learning / transformer models (e.g., BERT)
- Real-time ticket prediction API

## Author

Naga Nikhil Battula

## License

This project is licensed under the [MIT License](LICENSE).
