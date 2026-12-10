# 🛒 E-Commerce Recommender — Collaborative Filtering

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![implicit](https://img.shields.io/badge/implicit-ALS-6f42c1)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)

> A product recommendation engine for an online store: enter a customer ID, get the products they are most likely to buy next, based on what similar customers bought. Served through a **Streamlit** app and a **FastAPI** endpoint.

---

## 🎯 How it works

The model uses **collaborative filtering with implicit feedback**: there are no ratings, only purchase history. It learns from the patterns "customers who bought X also bought Y".

| Element | Detail |
|---|---|
| **Algorithm** | Alternating Least Squares (ALS) from the [`implicit`](https://github.com/benfred/implicit) library, 64 latent factors |
| **Input** | Customer × product interaction matrix (sparse) |
| **Size** | 4,338 customers · 3,665 products · ~267,000 interactions |
| **Output** | Top-N products for a customer, with a relevance score |

### Example: customer 17850

| Stock code | Product | Score |
|---|---|:---:|
| 22834 | Hand warmer Babushka design | 1.108 |
| 22866 | Hand warmer Scotty dog design | 0.994 |
| 23439 | Hand warmer red love heart | 0.971 |
| 22865 | Hand warmer owl design | 0.969 |
| 22867 | Hand warmer bird design | 0.961 |

The model has learned that this customer belongs to a group that buys the "hand warmer" product family.

---

## 📁 Repository structure

```
ecommerce-recommender/
├── recommender_model.pkl   # ALS model + customer/product mappings + interaction matrix + product names
├── ui.py                   # Streamlit app
├── app1.py                 # FastAPI endpoint
├── requirements.txt        # Dependencies for the Streamlit app
└── requirements-api.txt    # Dependencies for the API
```

---

## ▶️ How to run

```bash
git clone https://github.com/knp42/ecommerce-recommender.git
cd ecommerce-recommender
```

**Streamlit app**

```bash
pip install -r requirements.txt
streamlit run ui.py
```

**FastAPI endpoint**

```bash
pip install -r requirements-api.txt
uvicorn app1:app --reload
```

Then call `GET http://127.0.0.1:8000/recommend/17850?top_n=5`:

```json
{
  "customer_id": 17850,
  "recommendations": [
    { "stock_code": "22834", "description": "HAND WARMER BABUSHKA DESIGN", "score": 1.108 }
  ]
}
```

Unknown customers return `404 Client non trouvé (Cold Start)`.

---

## 🚀 Next steps

- [ ] Add the training notebook (data cleaning, matrix construction, ALS training)
- [ ] Evaluate offline with precision@k / recall@k on a held-out set of purchases
- [ ] Handle **cold start**: recommend best-sellers to new customers instead of returning an error
- [ ] Exclude products the customer has already bought, or add "similar products" for a given item

---

## 🔗 Related projects

- [credit-card-fraud-detection](https://github.com/knp42/credit-card-fraud-detection) — real-time fraud detection with XGBoost and SHAP
- [unsupervised-ml-projects](https://github.com/knp42/unsupervised-ml-projects) — customer segmentation, anomaly detection, topic modeling
- [supervised-ml-projects](https://github.com/knp42/supervised-ml-projects) — Heart Disease, Titanic, Wine Quality

## 👤 Author

**Paulareine Kenfack**, Skills Improv (data career training) · [LinkedIn](https://www.linkedin.com/in/paulareine-kenfack-nguimfack-8b5266278/)
