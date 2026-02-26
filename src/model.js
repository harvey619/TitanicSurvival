/**
 * Logistic Regression model with pre-trained weights from the Titanic dataset.
 * Features: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked, Title, Family_Size
 */

// Trained model weights
const COEFFICIENTS = [
  -1.025948840275398,   // Pclass
  -2.0973360502263647,  // Sex_encoded (male=1)
  -0.3956275992025944,  // Age (standardized)
  -0.4058002482563967,  // SibSp (standardized)
  -0.1339401560345801,  // Parch (standardized)
  0.1484314181374463,   // Fare (standardized)
  0.34497213212217553,  // Embarked_C
  0.30424182816561113,  // Embarked_Q
  0.591564910067444,    // Title_Miss
  1.2631465001816653,   // Title_Mrs
  2.6076942643360423,   // Title_Master
  -0.13903539892830538, // Title_Rare
  -0.3442648040353262,  // Family_Size (standardized)
  -0.42111793622779575  // IsAlone
];

const INTERCEPT = 2.7974295356762133;

// StandardScaler stats for continuous features: [Age, Fare, SibSp, Parch, Family_Size]
const SCALER_MEAN = [29.44519640852974, 32.204207968574636, 0.5230078563411896, 0.38159371492704824, 0.9046015712682379];
const SCALER_STD  = [13.237461231051013, 49.6655344447741, 1.1021244350892878, 0.8056047612452208, 1.6125528671095162];

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

/**
 * Standardize a value: (x - mean) / std
 */
function standardize(value, mean, std) {
  return (value - mean) / std;
}

/**
 * Predict survival probability given passenger features.
 * @param {Object} features - { pclass, sex, age, sibsp, parch, fare, embarked, title }
 * @returns {number} probability 0-1
 */
export function predictSurvival(features) {
  const { pclass, sex, age, sibsp, parch, fare, embarked, title } = features;

  // Encode sex
  const sexEncoded = sex === "male" ? 1 : 0;

  // Encode embarked (one-hot, S is baseline)
  const embarkedC = embarked === "C" ? 1 : 0;
  const embarkedQ = embarked === "Q" ? 1 : 0;

  // Encode title (one-hot, Mr is baseline)
  const titleMiss   = title === "Miss" ? 1 : 0;
  const titleMrs    = title === "Mrs" ? 1 : 0;
  const titleMaster = title === "Master" ? 1 : 0;
  const titleRare   = title === "Rare" ? 1 : 0;

  // Derived features
  const familySize = sibsp + parch;
  const isAlone = familySize === 0 ? 1 : 0;

  // Standardize continuous features
  const ageStd        = standardize(age, SCALER_MEAN[0], SCALER_STD[0]);
  const fareStd       = standardize(fare, SCALER_MEAN[1], SCALER_STD[1]);
  const sibspStd      = standardize(sibsp, SCALER_MEAN[2], SCALER_STD[2]);
  const parchStd      = standardize(parch, SCALER_MEAN[3], SCALER_STD[3]);
  const familySizeStd = standardize(familySize, SCALER_MEAN[4], SCALER_STD[4]);

  // Build feature vector in the same order as training
  const featureVector = [
    pclass,       // Pclass (1, 2, 3) — not standardized
    sexEncoded,   // Sex_encoded
    ageStd,       // Age
    sibspStd,     // SibSp
    parchStd,     // Parch
    fareStd,      // Fare
    embarkedC,    // Embarked_C
    embarkedQ,    // Embarked_Q
    titleMiss,    // Title_Miss
    titleMrs,     // Title_Mrs
    titleMaster,  // Title_Master
    titleRare,    // Title_Rare
    familySizeStd,// Family_Size
    isAlone       // IsAlone
  ];

  // Dot product + intercept
  let z = INTERCEPT;
  for (let i = 0; i < featureVector.length; i++) {
    z += COEFFICIENTS[i] * featureVector[i];
  }

  return sigmoid(z);
}

/**
 * Model accuracy info
 */
export const MODEL_ACCURACY = 0.8305;
