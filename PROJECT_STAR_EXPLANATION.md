# 🥗 AaharAlly — Detailed Project Explanation in STAR Format

> **S**ituation • **T**ask • **A**ction • **R**esult — why AaharAlly exists, what was built, how, and what it achieved.
> Monorepo: `website/` (Next.js 15 + React 19) + `ML_Service/` (Flask ML Brain) + `ML/` (Research).

## 0. Project At-a-Glance (TL;DR)

| Item | Details |
| :--- | :--- |
| **Name** | AaharAlly — Hybrid Intelligent Restaurant Recommendation System |
| **Core innovation** | 3-stage hybrid: K-Means (k=6) → SVD (50 factors) → Sentiment re-rank (TF-IDF+LR + Bi-LSTM) |
| **Safety layer** | Health filtering (Diabetes, Hypertension) + RAG chatbot over nutrition data |
| **Wow factor** | GenAI Plate Visualizer (Imagen 3) — preview of customized dishes |
| **Data** | MongoDB Atlas + Qdrant Cloud (vectors) |
| **Auth** | Clerk |
| **Deploy** | Vercel (website) + Render (ML_Service), AWS ECS/Fargate path documented |
| **Accuracy** | ~91.2% pilot (F1-validated) |

<!--PART2-->

## 1. STAR — S (Situation: Context, Problem, Constraints)

### 1.1 Market situation
- Food-delivery discovery relies on generic popularity, paid boosts, discounts. Small restaurants cannot afford data science, so only big chains get personalization.
- Users face choice overload, irrelevant suggestions, and zero health-awareness (a diabetic user sees the same sugary dishes as everyone else).
- Reviews are reduced to a star average. Text nuance ("spicy but good" vs "spicy and inedible") is lost.

### 1.2 Technical constraints
1. **Cold start:** new users have zero order history; pure collaborative filtering fails.
2. **Latency SLA:** SVD + LSTM inference per request would break P99 < 200ms.
3. **Serverless limits:** TensorFlow / scikit-learn / surprise bloat Vercel bundles, cause cold starts.
4. **Trust gap:** customization ("remove cheese, add olives") is blind without a preview.
5. **Health risk:** no link between medical conditions and menu ingredients.
6. **Sparse noisy data:** mock CSVs (`MOCK_DATA.csv`, `train_data.csv`, `final_updated_dataset.csv`), missing ages, inconsistent gender strings, short reviews.

> Core question: how to give a new user a relevant, safe, sentiment-aware, visually-confident recommendation in <20ms with no history?

## 2. STAR — T (Task: Objectives and Success Criteria)

Build a full-stack platform + research-grade ML brain that:

1. Solves cold start with only age + gender (K-Means clustering).
2. Personalizes for returning users via latent taste factors (SVD).
3. Understands language not just stars (Logistic Regression + Bi-LSTM), robust to few-review bias (Wilson Score).
4. Protects health: condition filter + RAG chatbot grounded in nutrition data.
5. Builds visual confidence: Imagen 3 plate preview on customization.
6. Empowers restaurants: cluster insights + sentiment trends per dish.
7. Stays fast: sub-20ms reads, decoupled training, microservice split, FastAPI + AWS path.
8. Proves rigor: reproducible notebooks, ~91.2% checks, HLD/LLD + Mermaid + math.

Non-functional: monorepo `website/`, `ML_Service/`, `ML/`; Clerk auth; MongoDB + Qdrant; Vercel + Render; shareable URLs (`?health_condition=Diabetes`); Tailwind + Framer Motion UI.

<!--PART3-->

## 3. STAR — A (Action: What Was Built and How)

### 3.1 Architecture (HLD)
- `Next.js 15 UI -> API routes (/api/recommendations, /api/Users, /api/orders, /api/visualize-food) -> MongoDB Atlas (cache) + Qdrant (vectors) -> Python ML microservice (K-Means + SVD + Bi-LSTM) -> Gemini / Imagen 3`.
- Microservice isolation: UI on Vercel serverless; heavy ML on Render (ECS/Fargate path). Batch retraining (`scripts/index-qdrant.js`, SVD fitting) runs on cron / SageMaker Jobs via EventBridge.
- Async decoupled latency: training writes user vectors + sentiment multipliers + `cluster_popularity` + `restaurant_popularity` to `aahar_ally_ml` DB. Request path is one cached Mongo read, no live matrix math.
- Key files: `website/src/components/Recommendations.tsx`, `website/src/app/models/HealthCache.js`, `ML_Service/app.py` (`/api/train`), `ML/adding_accuracy_checks.py`.

### 3.2 Cold-start engine — K-Means (k=6)
- Preprocessing: `KNNImputer` (age), gender standardization (`m/man/boy -> male`), `LabelEncoder`, `OneHotEncoder` (meal), `MinMaxScaler`, `PCA`.
- New user maps to nearest centroid, gets that cluster's top dishes. Files: `ML/clustering.py`, `clustering_new.py`, chart `kmeans_clusters.png`.
- UI: `AgeModal.tsx` + `ProfileCompletionModal.tsx` capture demographics via Clerk `useUser`; `useEffect` loads cluster feed on mount.

### 3.3 Personalization — SVD (50 factors)
- Decomposes implicit rating matrix R (m x n) approx U * Sigma * V_T via `scikit-surprise SVD`, `cross_validate`, persists U/V/biases to `models` collection.
- Ranking = SVD score biased by restaurant popularity, then sentiment re-rank. Validation: `basic_model_training.py`, `check_new.py`, `svd_metrics.png`.

### 3.4 Sentiment — TF-IDF + LR + Bi-LSTM + Wilson
- Dual scorer: `TfidfVectorizer + LogisticRegression` baseline and `Embedding -> Bi-LSTM -> Dropout -> Dense` (Keras, `max_seq_len=100`) in `ML/lstm_sent.py`, `sentiment.py`, `sentiment_agg.py`.
- Auto-label: `TextBlob` polarity + negation guard (`not/never/no/terrible/bad/awful/worst -> 0`).
- Wilson lower bound stops 1-review 100% items beating 900/1000-review 90% items: S = (p + z2/2n - z*sqrt(p(1-p)/n + z2/4n2)) / (1+z2/n), z=1.96.
- Feedback loop: `/api/orders/review` pushes/purges `recommendedCategories`; next reload re-ranks home feed.

### 3.5 Dietary safety + RAG
- `Filter.tsx` + `useSearchParams (?health_condition=)` + `useRef ignoreNextEffect` guard gives shareable, loop-free filtering.
- Qdrant vectors over menu/nutrition + Gemini answers ("2000mg salt pickle unsafe for BP?"). Seeds: `seed-health.js`, `debug-health-content.js`; model `HealthCache.js`.

### 3.6 Plate Visualizer + analytics + search
- `PlateVisualizer.tsx -> /api/visualize-food -> Imagen 3` photorealistic preview. Prototypes: `ML/image.py`, `visual.py`, `unsplash.py`.
- Admin (`src/components/admin/`, `src/app/admin/`): cluster engagement + sentiment trends (`recharts`, `chart.js`). Hybrid keyword + Qdrant semantic search (`/api/Users`, `debug-search*.js`). Experiments in `mds/ideas.md`: forecasting, happy-hour pricing, churn, voice (`voice.py`), RL drone sim.

### 3.7 Frontend hooks discipline
- `useState` (items/loading/reviewText), `useEffect` (fetch + Clerk check), `useRef` (loop guard), `useSearchParams` (shareable filters), `useUser` (identity). Tailwind + Framer Motion, Leaflet maps, `react-hot-toast`. FastAPI `async def recommend()` + Pydantic path gives 2-5x Flask throughput.

<!--PART4-->

## 4. STAR — R (Result: Outcomes, Metrics, Impact)

### 4.1 Functional results
- New user gets instant cluster feed; returning user gets SVD-personalized feed; reviewer triggers visible re-rank on reload.
- Diabetic/hypertensive users get filtered menus + grounded RAG answers.
- Custom plate preview removes ordering hesitation; restaurants see who (cluster) loves what (sentiment per dish).

### 4.2 Quantitative results
- ~91.2% pilot accuracy (F1/accuracy scripts in `ML/`).
- Sub-20ms recommendation reads (cached Mongo lookup), meeting P99 <200ms SLA.
- Live split Vercel + Render; AWS design (Route53 -> CloudFront -> ALB -> ECS Fargate A/B + SageMaker batch) ready for 1000s concurrent.
- Reproducibility: `train_data.csv` (167k rows in service), `final_updated_dataset.csv`, `lstm_history.png`, `svd_metrics.png`.

### 4.3 Limitations and next steps
- Mock data needs real order volume for SVD stability; LSTM needs larger labeled corpus.
- Next: Flask -> FastAPI + Uvicorn, Pydantic validation, Redis cache, EventBridge retraining, A/B Wilson vs Bayesian average, multilingual + voice ordering.

## 5. STAR Stories Per Feature (Interview-ready)

1. **Hybrid recommender** — S: cold start kills relevance. T: recommend with zero history, improve with history. A: K-Means(k=6)+PCA day-0, SVD(50) after, Wilson sentiment re-rank. R: instant then personalized relevance, ~91% accuracy, <20ms.
2. **Sentiment re-rank** — S: 2-review 4.8 beats 2000-review 4.5. T: fair ranking. A: Bi-LSTM + LR + Wilson bound. R: fixed niche bias; "spicy but good" vs "spicy and inedible".
3. **Dietary RAG** — S: unsafe suggestions. T: safe explainable menu. A: condition filter + Qdrant + Gemini. R: filtered menu + cited answers, shareable links.
4. **Visualizer** — S: customization anxiety. T: show before ordering. A: Imagen 3 via `/api/visualize-food`. R: trust, fewer returns.
5. **Scale** — S: per-request SVD/LSTM too slow, TF bloats serverless. T: P99 <200ms. A: offline train to Mongo cache, split front/brain. R: sub-20ms, autoscale, isolated training.

## 6. How to Run / Demo

```bash
cd website; npm install; npm run dev        # http://localhost:3000
cd ML_Service; pip install -r requirements.txt; python app.py   # POST /api/train
cd ML; pip install -r requirements.txt; python adding_accuracy_checks.py
```

Demo: 1) new user enters age/gender, see cluster feed. 2) order + review "too salty but tasty", reload, see re-rank. 3) set Diabetes, menu filters, ask RAG "is gulab jamun safe?". 4) customize dish, see Imagen preview. 5) open admin, see cluster + sentiment charts.

*Sources inspected Oct 2026: root `README.md`, `website/package.json`, `ML_Service/app.py` + `requirements.txt`, `ML/` notebooks/CSVs, `mds/ideas.md`, `website/src/app`, `website/src/components`.*
