import { predictSurvival, MODEL_ACCURACY } from './model.js';

// Default form values
const defaults = {
  pclass: 3,
  sex: 'male',
  age: 29,
  sibsp: 0,
  parch: 0,
  fare: 32,
  embarked: 'S',
  title: 'Mr',
};

// Title options based on sex
const TITLE_OPTIONS = {
  male: ['Mr', 'Master', 'Rare'],
  female: ['Miss', 'Mrs', 'Rare'],
};

/**
 * Create the entire app UI and attach event listeners.
 */
export function createApp(container) {
  container.innerHTML = `
    <div class="bg-waves"></div>
    <div class="particles" id="particles"></div>

    <header class="header">
      <div class="header-content">
        <div class="logo-group">
          <div class="ship-icon">⚓</div>
          <div>
            <h1 class="title">Titanic Survival Predictor</h1>
            <p class="subtitle">Logistic Regression Model · ${(MODEL_ACCURACY * 100).toFixed(1)}% Accuracy</p>
          </div>
        </div>
      </div>
    </header>

    <main class="main-content">
      <div class="prediction-grid">
        <!-- Input Panel -->
        <section class="glass-card input-panel" id="inputPanel">
          <div class="card-header">
            <h2>Passenger Details</h2>
            <span class="badge">Input Features</span>
          </div>

          <form id="predictionForm" class="prediction-form">
            <!-- Row 1: Class & Sex -->
            <div class="form-row">
              <div class="form-group">
                <label for="pclass">Passenger Class</label>
                <div class="select-wrapper">
                  <select id="pclass" name="pclass">
                    <option value="1">1st Class — Upper</option>
                    <option value="2">2nd Class — Middle</option>
                    <option value="3" selected>3rd Class — Lower</option>
                  </select>
                </div>
              </div>
              <div class="form-group">
                <label for="sex">Sex</label>
                <div class="toggle-group" id="sexToggle">
                  <button type="button" class="toggle-btn" data-value="male" data-active="true">
                    <span class="toggle-icon">♂</span> Male
                  </button>
                  <button type="button" class="toggle-btn" data-value="female">
                    <span class="toggle-icon">♀</span> Female
                  </button>
                </div>
              </div>
            </div>

            <!-- Row 2: Age -->
            <div class="form-group full-width">
              <label for="age">Age <span class="value-display" id="ageValue">29</span></label>
              <input type="range" id="age" name="age" min="0" max="80" value="29" step="1" />
              <div class="range-labels">
                <span>Infant</span><span>Child</span><span>Young Adult</span><span>Middle Age</span><span>Senior</span>
              </div>
            </div>

            <!-- Row 3: Title & Embarked -->
            <div class="form-row">
              <div class="form-group">
                <label for="title">Title</label>
                <div class="select-wrapper">
                  <select id="title" name="title">
                    <option value="Mr" selected>Mr</option>
                    <option value="Master">Master (Boy)</option>
                    <option value="Rare">Rare (Dr, Rev, etc.)</option>
                  </select>
                </div>
              </div>
              <div class="form-group">
                <label for="embarked">Port of Embarkation</label>
                <div class="select-wrapper">
                  <select id="embarked" name="embarked">
                    <option value="S" selected>Southampton</option>
                    <option value="C">Cherbourg</option>
                    <option value="Q">Queenstown</option>
                  </select>
                </div>
              </div>
            </div>

            <!-- Row 4: Fare -->
            <div class="form-group full-width">
              <label for="fare">Fare (£) <span class="value-display" id="fareValue">£32</span></label>
              <input type="range" id="fare" name="fare" min="0" max="300" value="32" step="1" />
              <div class="range-labels">
                <span>£0</span><span>£75</span><span>£150</span><span>£225</span><span>£300</span>
              </div>
            </div>

            <!-- Row 5: SibSp & Parch -->
            <div class="form-row">
              <div class="form-group">
                <label for="sibsp">Siblings / Spouse <span class="value-display" id="sibspValue">0</span></label>
                <input type="range" id="sibsp" name="sibsp" min="0" max="8" value="0" step="1" />
              </div>
              <div class="form-group">
                <label for="parch">Parents / Children <span class="value-display" id="parchValue">0</span></label>
                <input type="range" id="parch" name="parch" min="0" max="6" value="0" step="1" />
              </div>
            </div>
          </form>
        </section>

        <!-- Result Panel -->
        <section class="glass-card result-panel" id="resultPanel">
          <div class="card-header">
            <h2>Survival Prediction</h2>
            <span class="badge badge-accent">Live Result</span>
          </div>

          <div class="gauge-container">
            <div class="gauge" id="gauge">
              <svg viewBox="0 0 200 200" class="gauge-svg">
                <defs>
                  <linearGradient id="gaugeGradient" x1="0%" y1="0%" x2="100%" y2="0%">
                    <stop offset="0%" style="stop-color:#ef4444"/>
                    <stop offset="50%" style="stop-color:#f59e0b"/>
                    <stop offset="100%" style="stop-color:#22c55e"/>
                  </linearGradient>
                </defs>
                <circle cx="100" cy="100" r="85" class="gauge-bg" />
                <circle cx="100" cy="100" r="85" class="gauge-fill" id="gaugeFill"
                  stroke-dasharray="534.07"
                  stroke-dashoffset="534.07" />
              </svg>
              <div class="gauge-center">
                <div class="gauge-percent" id="gaugePercent">0%</div>
                <div class="gauge-label" id="gaugeLabel">Calculating...</div>
              </div>
            </div>
          </div>

          <div class="verdict-card" id="verdictCard">
            <div class="verdict-icon" id="verdictIcon">🚢</div>
            <div class="verdict-text" id="verdictText">
              Adjust passenger details to see the survival prediction.
            </div>
          </div>

          <div class="factors-grid" id="factorsGrid">
            <!-- Filled by JS -->
          </div>
        </section>
      </div>

      <!-- Dataset Insights -->
      <section class="glass-card insights-panel">
        <div class="card-header">
          <h2>Dataset Insights</h2>
          <span class="badge">892 Passengers</span>
        </div>
        <div class="insights-grid">
          <div class="insight-card">
            <div class="insight-header">
              <span class="insight-title">Overall Survival Rate</span>
            </div>
            <div class="insight-bar-container">
              <div class="insight-bar" style="--bar-width: 38.4%; --bar-color: var(--accent);">
                <span class="insight-bar-label">38.4%</span>
              </div>
            </div>
          </div>

          <div class="insight-card">
            <div class="insight-header">
              <span class="insight-title">Survival by Class</span>
            </div>
            <div class="insight-bars">
              <div class="labeled-bar">
                <span class="bar-label">1st</span>
                <div class="insight-bar-container">
                  <div class="insight-bar" style="--bar-width: 63%; --bar-color: #22c55e;">
                    <span class="insight-bar-label">63%</span>
                  </div>
                </div>
              </div>
              <div class="labeled-bar">
                <span class="bar-label">2nd</span>
                <div class="insight-bar-container">
                  <div class="insight-bar" style="--bar-width: 47.3%; --bar-color: #f59e0b;">
                    <span class="insight-bar-label">47%</span>
                  </div>
                </div>
              </div>
              <div class="labeled-bar">
                <span class="bar-label">3rd</span>
                <div class="insight-bar-container">
                  <div class="insight-bar" style="--bar-width: 24.2%; --bar-color: #ef4444;">
                    <span class="insight-bar-label">24%</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="insight-card">
            <div class="insight-header">
              <span class="insight-title">Survival by Sex</span>
            </div>
            <div class="insight-bars">
              <div class="labeled-bar">
                <span class="bar-label">Female</span>
                <div class="insight-bar-container">
                  <div class="insight-bar" style="--bar-width: 74.2%; --bar-color: #a78bfa;">
                    <span class="insight-bar-label">74%</span>
                  </div>
                </div>
              </div>
              <div class="labeled-bar">
                <span class="bar-label">Male</span>
                <div class="insight-bar-container">
                  <div class="insight-bar" style="--bar-width: 18.9%; --bar-color: #38bdf8;">
                    <span class="insight-bar-label">19%</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div class="insight-card">
            <div class="insight-header">
              <span class="insight-title">Survival by Port</span>
            </div>
            <div class="insight-bars">
              <div class="labeled-bar">
                <span class="bar-label">Cherbourg</span>
                <div class="insight-bar-container">
                  <div class="insight-bar" style="--bar-width: 55.4%; --bar-color: #22c55e;">
                    <span class="insight-bar-label">55%</span>
                  </div>
                </div>
              </div>
              <div class="labeled-bar">
                <span class="bar-label">Queenstown</span>
                <div class="insight-bar-container">
                  <div class="insight-bar" style="--bar-width: 39.0%; --bar-color: #f59e0b;">
                    <span class="insight-bar-label">39%</span>
                  </div>
                </div>
              </div>
              <div class="labeled-bar">
                <span class="bar-label">Southampton</span>
                <div class="insight-bar-container">
                  <div class="insight-bar" style="--bar-width: 33.7%; --bar-color: #ef4444;">
                    <span class="insight-bar-label">34%</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- Model Info -->
      <section class="glass-card model-info-panel">
        <div class="card-header">
          <h2>About the Model</h2>
          <span class="badge">Logistic Regression</span>
        </div>
        <div class="model-info-grid">
          <div class="model-stat">
            <div class="stat-value">${(MODEL_ACCURACY * 100).toFixed(1)}%</div>
            <div class="stat-label">Training Accuracy</div>
          </div>
          <div class="model-stat">
            <div class="stat-value">14</div>
            <div class="stat-label">Features Used</div>
          </div>
          <div class="model-stat">
            <div class="stat-value">892</div>
            <div class="stat-label">Training Samples</div>
          </div>
          <div class="model-stat">
            <div class="stat-value">σ(z)</div>
            <div class="stat-label">Sigmoid Activation</div>
          </div>
        </div>
        <p class="model-description">
          This model uses <strong>logistic regression</strong> trained on the historical Titanic passenger data.
          Features include passenger class, sex, age, family aboard, fare paid, port of embarkation, and title.
          Continuous features are standardized using z-score normalization. The prediction runs entirely in your browser — no data is sent to any server.
        </p>
      </section>
    </main>

    <footer class="footer">
      <p>Built with real Titanic passenger data · Logistic Regression · Client-Side ML</p>
    </footer>
  `;

  // --- Event Listeners ---
  const form = document.getElementById('predictionForm');

  // Sex toggle
  const sexToggle = document.getElementById('sexToggle');
  const sexBtns = sexToggle.querySelectorAll('.toggle-btn');
  let currentSex = 'male';

  sexBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      sexBtns.forEach(b => b.removeAttribute('data-active'));
      btn.setAttribute('data-active', 'true');
      currentSex = btn.dataset.value;
      updateTitleOptions(currentSex);
      updatePrediction();
    });
  });

  // Range sliders
  ['age', 'fare', 'sibsp', 'parch'].forEach(id => {
    const el = document.getElementById(id);
    el.addEventListener('input', () => {
      const display = document.getElementById(id + 'Value');
      if (id === 'fare') {
        display.textContent = `£${el.value}`;
      } else {
        display.textContent = el.value;
      }
      updatePrediction();
    });
  });

  // Selects
  ['pclass', 'title', 'embarked'].forEach(id => {
    document.getElementById(id).addEventListener('change', updatePrediction);
  });

  function updateTitleOptions(sex) {
    const titleSelect = document.getElementById('title');
    const options = TITLE_OPTIONS[sex];
    const currentTitle = titleSelect.value;
    titleSelect.innerHTML = options.map(t => {
      const labels = { Mr: 'Mr', Mrs: 'Mrs', Miss: 'Miss', Master: 'Master (Boy)', Rare: 'Rare (Dr, Rev, etc.)' };
      return `<option value="${t}" ${t === (options.includes(currentTitle) ? currentTitle : options[0]) ? 'selected' : ''}>${labels[t]}</option>`;
    }).join('');
  }

  function getFormValues() {
    return {
      pclass: parseInt(document.getElementById('pclass').value),
      sex: currentSex,
      age: parseFloat(document.getElementById('age').value),
      sibsp: parseInt(document.getElementById('sibsp').value),
      parch: parseInt(document.getElementById('parch').value),
      fare: parseFloat(document.getElementById('fare').value),
      embarked: document.getElementById('embarked').value,
      title: document.getElementById('title').value,
    };
  }

  function updatePrediction() {
    const features = getFormValues();
    const probability = predictSurvival(features);
    const percent = Math.round(probability * 100);

    // Update gauge
    const circumference = 2 * Math.PI * 85;
    const offset = circumference - (probability * circumference);
    const gaugeFill = document.getElementById('gaugeFill');
    const gaugePercent = document.getElementById('gaugePercent');
    const gaugeLabel = document.getElementById('gaugeLabel');

    gaugeFill.style.strokeDashoffset = offset;

    // Color based on probability
    let color;
    if (probability >= 0.6) {
      color = '#22c55e';
    } else if (probability >= 0.35) {
      color = '#f59e0b';
    } else {
      color = '#ef4444';
    }
    gaugeFill.style.stroke = color;
    gaugePercent.textContent = `${percent}%`;
    gaugePercent.style.color = color;

    // Label
    if (probability >= 0.7) {
      gaugeLabel.textContent = 'Very Likely to Survive';
    } else if (probability >= 0.5) {
      gaugeLabel.textContent = 'Likely to Survive';
    } else if (probability >= 0.35) {
      gaugeLabel.textContent = 'Uncertain';
    } else if (probability >= 0.15) {
      gaugeLabel.textContent = 'Unlikely to Survive';
    } else {
      gaugeLabel.textContent = 'Very Unlikely to Survive';
    }

    // Verdict
    const verdictIcon = document.getElementById('verdictIcon');
    const verdictText = document.getElementById('verdictText');
    const verdictCard = document.getElementById('verdictCard');

    verdictCard.className = 'verdict-card';
    if (probability >= 0.5) {
      verdictIcon.textContent = '🎉';
      verdictCard.classList.add('verdict-survived');
      verdictText.innerHTML = `<strong>Survived!</strong> This passenger profile has a <strong>${percent}%</strong> chance of survival. Key factors: ${getSurvivalFactors(features, probability)}`;
    } else {
      verdictIcon.textContent = '💀';
      verdictCard.classList.add('verdict-perished');
      verdictText.innerHTML = `<strong>Did Not Survive.</strong> This passenger profile has only a <strong>${percent}%</strong> chance of survival. Key factors: ${getSurvivalFactors(features, probability)}`;
    }

    // Factors grid
    updateFactorsGrid(features, probability);
  }

  function getSurvivalFactors(features, prob) {
    const factors = [];
    if (features.sex === 'female') factors.push('being female (+)');
    else factors.push('being male (−)');

    if (features.pclass === 1) factors.push('1st class (+)');
    else if (features.pclass === 3) factors.push('3rd class (−)');

    if (features.age < 10) factors.push('young age (+)');
    else if (features.age > 55) factors.push('older age (−)');

    if (features.title === 'Master') factors.push('child title (+)');
    if (features.title === 'Mrs') factors.push('Mrs title (+)');

    return factors.slice(0, 3).join(', ');
  }

  function updateFactorsGrid(features, prob) {
    const grid = document.getElementById('factorsGrid');

    const factors = [
      { label: 'Sex', value: features.sex === 'male' ? '♂ Male' : '♀ Female', impact: features.sex === 'female' ? 'positive' : 'negative' },
      { label: 'Class', value: ['', '1st', '2nd', '3rd'][features.pclass], impact: features.pclass === 1 ? 'positive' : features.pclass === 3 ? 'negative' : 'neutral' },
      { label: 'Age', value: `${features.age} yrs`, impact: features.age < 15 ? 'positive' : features.age > 50 ? 'negative' : 'neutral' },
      { label: 'Fare', value: `£${features.fare}`, impact: features.fare > 100 ? 'positive' : features.fare < 10 ? 'negative' : 'neutral' },
    ];

    grid.innerHTML = factors.map(f => `
      <div class="factor-chip factor-${f.impact}">
        <span class="factor-label">${f.label}</span>
        <span class="factor-value">${f.value}</span>
      </div>
    `).join('');
  }

  // Create particles
  createParticles();

  // Initial prediction
  updatePrediction();

  // Animate insight bars on scroll
  setTimeout(() => {
    document.querySelectorAll('.insight-bar').forEach(bar => {
      bar.style.width = bar.style.getPropertyValue('--bar-width');
    });
  }, 500);
}

function createParticles() {
  const container = document.getElementById('particles');
  if (!container) return;
  for (let i = 0; i < 30; i++) {
    const particle = document.createElement('div');
    particle.className = 'particle';
    particle.style.left = `${Math.random() * 100}%`;
    particle.style.top = `${Math.random() * 100}%`;
    particle.style.animationDelay = `${Math.random() * 8}s`;
    particle.style.animationDuration = `${6 + Math.random() * 8}s`;
    particle.style.width = particle.style.height = `${2 + Math.random() * 4}px`;
    container.appendChild(particle);
  }
}
