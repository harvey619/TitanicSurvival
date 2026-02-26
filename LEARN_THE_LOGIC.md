# 🧠 How This Titanic Survival Predictor Works

### A Beginner-Friendly Guide to Logistic Regression

> You don't need any prior machine learning knowledge to follow this guide.
> We'll build up from zero, step by step, using the actual code in this project.

---

## Table of Contents

1. [The Big Picture](#1-the-big-picture)
2. [Step 1: Understanding the Data](#2-step-1-understanding-the-data)
3. [Step 2: Cleaning the Data](#3-step-2-cleaning-the-data)
4. [Step 3: What is Logistic Regression?](#4-step-3-what-is-logistic-regression)
5. [Step 4: Training the Model](#5-step-4-training-the-model)
6. [Step 5: Making Predictions](#6-step-5-making-predictions)
7. [Step 6: Bringing It to the Browser](#7-step-6-bringing-it-to-the-browser)
8. [Key Takeaways](#8-key-takeaways)
9. [Glossary](#9-glossary)

---

## 1. The Big Picture

On April 15, 1912, the Titanic sank after hitting an iceberg. About 1,500 of the 2,224 passengers died. But survival wasn't random — **your chances depended heavily on who you were**: your class, sex, age, and more.

We have real data on 892 passengers. For each one, we know details like their age, ticket class, and — crucially — **whether they survived or not**. Our goal:

> **Given a new passenger's details, can we predict whether they would have survived?**

This is a **classification problem** — we want to sort passengers into two categories:
- ✅ **Survived** (1)
- ❌ **Did not survive** (0)

The algorithm we use is called **Logistic Regression**. Don't let the name scare you — it's one of the simplest and most intuitive ML algorithms.

---

## 2. Step 1: Understanding the Data

Open `real_titanic_clean.csv`. Each row is one passenger. Here are the key columns:

| Column | What It Means | Example |
|--------|--------------|---------|
| `Pclass` | Ticket class (1 = rich, 3 = poor) | 3 |
| `Sex` | male or female | male |
| `Age` | Age in years | 22 |
| `SibSp` | # of siblings/spouse aboard | 1 |
| `Parch` | # of parents/children aboard | 0 |
| `Fare` | How much they paid (in £) | 7.25 |
| `Embarked` | Port they boarded from (S/C/Q) | S |
| `Title` | Mr, Mrs, Miss, Master, etc. | Mr |
| **`Survived`** | **Did they survive? (0 = No, 1 = Yes)** | **0** |

This `Survived` column is our **target** — it's what we want to predict. Everything else is a **feature** — an input we use to make that prediction.

### Why these features matter (intuition)

Think about who got priority on lifeboats:

- **Women and children first** → `Sex` and `Age` matter a lot
- **Rich passengers had better access** → `Pclass` and `Fare` matter
- **Families tried to stay together** → `SibSp` and `Parch` matter
- **Some ports had more wealthy passengers** → `Embarked` matters

---

## 3. Step 2: Cleaning the Data

Raw data is messy. Before we can use it, we need to fix things. Here's what our `train_model.py` script does:

### Problem 1: Computers don't understand text

The `Sex` column says "male" or "female" — but math only works with numbers. So we **encode** it:

```
male   → 1
female → 0
```

Same for `Embarked`. Since it has 3 options (S, C, Q), we use **one-hot encoding**:

```
Southampton (S) → Embarked_C = 0, Embarked_Q = 0   (S is the "default")
Cherbourg   (C) → Embarked_C = 1, Embarked_Q = 0
Queenstown  (Q) → Embarked_C = 0, Embarked_Q = 1
```

> **Why not just use S=1, C=2, Q=3?**
> Because that would imply Q > C > S, as if there's an order. One-hot encoding avoids this false ranking.

### Problem 2: Features have different scales

Age ranges from 0 to 80. Fare ranges from 0 to 512. If we feed these raw numbers in, the model will think Fare is "more important" just because the numbers are bigger. That's wrong.

We fix this with **standardization** (z-score normalization):

```
standardized_value = (value - mean) / standard_deviation
```

For example, if the average age is 29.4 and the standard deviation is 13.2:
- Age 29 → (29 - 29.4) / 13.2 = **-0.03** (close to average)
- Age 70 → (70 - 29.4) / 13.2 = **+3.07** (way above average)

Now all features roughly range from -3 to +3. Fair comparison!

### Problem 3: We need useful derived features

We also create new features from existing ones:

```
Family_Size = SibSp + Parch       (total family members aboard)
IsAlone     = 1 if Family_Size=0  (was the passenger alone?)
```

After cleaning, our **14 features** are:

```
Pclass, Sex_encoded, Age*, SibSp*, Parch*, Fare*,
Embarked_C, Embarked_Q,
Title_Miss, Title_Mrs, Title_Master, Title_Rare,
Family_Size*, IsAlone

(* = standardized)
```

---

## 4. Step 3: What is Logistic Regression?

### Starting with Linear Regression (the simpler cousin)

Imagine you want to predict someone's **weight** from their **height**. You'd draw a straight line through the data:

```
weight = slope × height + intercept
```

That's **linear regression**. It predicts a continuous number.

But we don't want a continuous number. We want a **probability** between 0 and 1:
- 0 = definitely did not survive
- 1 = definitely survived

### The Key Idea: The Sigmoid Function

Logistic regression works in two steps:

**Step 1:** Compute a score (called `z`) using a linear formula:

```
z = w₁×feature₁ + w₂×feature₂ + ... + w₁₄×feature₁₄ + bias
```

Where `w₁, w₂, ...` are **weights** (also called coefficients) and `bias` (also called intercept) is a constant. These are the numbers the model **learns** during training.

**Step 2:** Squash `z` into a probability using the **sigmoid function**:

```
probability = 1 / (1 + e^(-z))
```

Here's what this function looks like:

```
Probability
   1.0 |                          ___________
       |                     ___/
   0.5 |                ___/
       |           ___/
   0.0 |__________/
       +--------|---------|---------|--------→ z
              -4         0         4
```

No matter what value `z` is:
- If `z` is very negative → probability ≈ 0 (did not survive)
- If `z` is zero → probability = 0.5 (coin flip)
- If `z` is very positive → probability ≈ 1 (survived)

This is the entire formula. That's it. Logistic regression is really just:
> **A weighted sum of features, squeezed through a sigmoid.**

### In JavaScript (from our `src/model.js`):

```javascript
function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

// z = intercept + coeff[0]*feature[0] + coeff[1]*feature[1] + ...
```

---

## 5. Step 4: Training the Model

"Training" means **finding the best weights**. But how?

### The Intuition

Imagine you start with random weights. You run all 892 passengers through the formula and compare the predictions to the actual outcomes:

- Passenger who survived → model says 0.9? **Good!** ✅
- Passenger who survived → model says 0.1? **Bad!** ❌

Training is an optimization process that **adjusts the weights to minimize errors** across all passengers. The algorithm (called "gradient descent") nudges each weight up or down, little by little, until the predictions are as good as they can get.

In our code, Python's `sklearn` library does this for us:

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X, y)  # X = features, y = survived (0 or 1)
```

After training, the model tells us:

### The Learned Weights (Coefficients)

| Feature | Weight | Meaning |
|---------|--------|---------|
| Pclass | **-1.03** | Higher class number → lower survival (3rd class is worse) |
| Sex (male=1) | **-2.10** | Being male drastically reduces survival |
| Age | **-0.40** | Older passengers had lower survival |
| SibSp | **-0.41** | More siblings/spouse → slightly lower survival |
| Parch | **-0.13** | Minor effect |
| Fare | **+0.15** | Higher fare → slightly better survival |
| Embarked_C | **+0.34** | Boarding at Cherbourg slightly helps |
| Embarked_Q | **+0.30** | Boarding at Queenstown slightly helps |
| Title_Miss | **+0.59** | Being a Miss helps |
| Title_Mrs | **+1.26** | Being a Mrs helps more |
| Title_Master | **+2.61** | Being a Master (young boy) helps a lot |
| Title_Rare | **-0.14** | Rare titles (Dr, Rev) — slight negative |
| Family_Size | **-0.34** | Larger families had lower survival |
| IsAlone | **-0.42** | Being alone also slightly hurt survival |
| **Intercept** | **+2.80** | Baseline (before any features) |

### How to Read These Weights

- **Negative weight** = this feature **reduces** the probability of survival
- **Positive weight** = this feature **increases** the probability of survival
- **Larger absolute value** = **stronger effect**

The biggest factor? **Sex** (weight = -2.10). Being male drops survival more than anything else. This matches history — "women and children first" was followed on the Titanic.

### Model Accuracy

Our model correctly predicts survival for **83% of passengers** in the training set. That's pretty good for such a simple model!

---

## 6. Step 5: Making Predictions

Let's trace through a real prediction.

### Example: 29-year-old woman, 1st class, fare £80, alone, Miss, Southampton

**Step 1: Prepare features**

```
Pclass       = 1
Sex_encoded  = 0        (female)
Age          = (29 - 29.4) / 13.2 = -0.03   (standardized)
SibSp        = (0 - 0.52) / 1.10  = -0.47   (standardized)
Parch        = (0 - 0.38) / 0.81  = -0.47   (standardized)
Fare         = (80 - 32.2) / 49.7 = 0.96    (standardized)
Embarked_C   = 0
Embarked_Q   = 0
Title_Miss   = 1
Title_Mrs    = 0
Title_Master = 0
Title_Rare   = 0
Family_Size  = (0 - 0.90) / 1.61  = -0.56   (standardized)
IsAlone      = 1
```

**Step 2: Compute z (weighted sum)**

```
z = 2.80                          (intercept)
  + (-1.03 × 1)                  Pclass
  + (-2.10 × 0)                  Sex (female = 0, so no penalty!)
  + (-0.40 × -0.03)              Age
  + (-0.41 × -0.47)              SibSp
  + (-0.13 × -0.47)              Parch
  + (0.15 × 0.96)                Fare
  + (0.34 × 0)                   Embarked_C
  + (0.30 × 0)                   Embarked_Q
  + (0.59 × 1)                   Title_Miss
  + (1.26 × 0)                   Title_Mrs
  + (2.61 × 0)                   Title_Master
  + (-0.14 × 0)                  Title_Rare
  + (-0.34 × -0.56)              Family_Size
  + (-0.42 × 1)                  IsAlone

z = 2.80 - 1.03 + 0 + 0.01 + 0.19 + 0.06 + 0.14
    + 0 + 0 + 0.59 + 0 + 0 + 0 + 0.19 - 0.42

z ≈ 2.53
```

**Step 3: Apply sigmoid**

```
probability = 1 / (1 + e^(-2.53))
            = 1 / (1 + 0.08)
            = 1 / 1.08
            ≈ 0.93
```

**Result: 93% chance of survival** ✅

That makes total sense — a 1st-class woman had excellent odds on the Titanic.

### Now compare: 30-year-old man, 3rd class, fare £8, alone, Mr, Southampton

The key differences:
- `Sex_encoded = 1` → adds `-2.10` (huge penalty)
- `Pclass = 3` → adds `-1.03 × 3 = -3.09` instead of `-1.03`
- `Title_Miss = 0` → loses the `+0.59` bonus

This gives `z ≈ -2.3`, and `sigmoid(-2.3) ≈ 0.09` → **9% chance of survival** ❌

---

## 7. Step 6: Bringing It to the Browser

Here's the elegant trick: **we don't need the training data or Python in the browser**.

Once the model is trained, all we need are:
1. The **14 weights** (coefficients)
2. The **intercept** (bias)
3. The **mean and standard deviation** for standardization

These are just numbers! We hardcode them into JavaScript (`src/model.js`), and the browser can make predictions instantly.

```
┌──────────────┐     train      ┌──────────┐    export    ┌──────────────┐
│  CSV Data    │ ──────────────→│  Python  │ ───────────→│  weights.json │
│ (892 rows)   │                │ (sklearn) │             │  (numbers)    │
└──────────────┘                └──────────┘             └──────┬───────┘
                                                                │
                                                          hardcode into
                                                                │
                                                        ┌───────▼────────┐
                                                        │  JavaScript    │
                                                        │  (model.js)    │
                                                        │                │
            User inputs ──→ preprocess ──→ z = Σ(wᵢxᵢ) + b ──→ sigmoid ──→ probability
```

The entire prediction is **one multiply-and-add operation + one division**. No servers, no APIs, no AI cloud services. Just math in your browser.

---

## 8. Key Takeaways

| Concept | One-Line Summary |
|---------|-----------------|
| **Supervised Learning** | Learning from labeled examples (we know who survived) |
| **Classification** | Predicting a category (survived vs. didn't) |
| **Features** | Input variables the model uses to make predictions |
| **Target** | The variable we're trying to predict (Survived) |
| **One-Hot Encoding** | Converting categories (S/C/Q) into binary columns |
| **Standardization** | Rescaling features to comparable ranges |
| **Logistic Regression** | Weighted sum + sigmoid = probability |
| **Training** | Finding the best weights by minimizing prediction errors |
| **Sigmoid Function** | Squashes any number into 0–1 range |
| **Coefficients** | Learned weights — how much each feature matters |
| **Intercept/Bias** | A baseline constant added before the sigmoid |

---

## 9. Glossary

- **Model**: A mathematical function that maps inputs to outputs. Here, it maps passenger details to a survival probability.
- **Training**: The process of finding the best parameters (weights) by examining data.
- **Feature**: An individual measurable property of the data (e.g., Age, Sex).
- **Target/Label**: The value we want to predict (Survived = 0 or 1).
- **Coefficient/Weight**: A number that represents how important a feature is and in which direction it pushes the prediction.
- **Sigmoid**: The S-shaped function σ(z) = 1/(1+e⁻ᶻ) that converts a raw score into a probability.
- **One-Hot Encoding**: Representing a categorical variable as a set of binary (0/1) columns.
- **Standardization (Z-Score)**: Transforming a feature so it has mean=0 and std=1, using (x-μ)/σ.
- **Gradient Descent**: The optimization algorithm that iteratively adjusts weights to minimize prediction errors.
- **Overfitting**: When a model memorizes the training data but fails on new data (not a major risk with logistic regression).

---

> **What's next?** Try changing the inputs in the web app and see how each feature affects the prediction. Notice how switching from male to female causes the biggest jump — that's the `-2.10` sex coefficient at work!
