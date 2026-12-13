/* API bridge: replaces the demo handlers with the FastAPI service. */
const isLocalDevelopment = ['localhost', '127.0.0.1'].includes(location.hostname);
const PLACEWISE_API = (window.PLACEWISE_API || (isLocalDevelopment ? 'http://localhost:8000' : '')).replace(/\/+$/, '');
const oldForm = document.querySelector('#form');
const apiForm = oldForm.cloneNode(true);
oldForm.replaceWith(apiForm);
const featureLabels = {
  cgpa: 'CGPA',
  internships_count: 'Internships',
  projects_count: 'Projects',
  certifications_count: 'Certifications',
  coding_skill_score: 'Coding skill',
  aptitude_score: 'Aptitude',
  communication_skill_score: 'Communication skill',
  mock_interview_score: 'Mock interview',
  attendance_percentage: 'Attendance',
  backlogs: 'Backlogs',
};

function renderFactors(factors) {
  const container = document.querySelector('.factors');
  container.replaceChildren();
  const validFactors = (factors || [])
    .filter((factor) => Number.isFinite(Number(factor.contribution)))
    .sort((left, right) => (
      Math.abs(Number(right.contribution)) - Math.abs(Number(left.contribution))
    ))
    .slice(0, 5);
  const maximum = Math.max(
    0.001,
    ...validFactors.map((factor) => Math.abs(Number(factor.contribution))),
  );
  for (const factor of validFactors) {
    const contribution = Number(factor.contribution);
    const row = document.createElement('span');
    row.append(document.createTextNode(featureLabels[factor.feature] || factor.feature));
    const value = document.createElement('b');
    value.textContent = `${contribution >= 0 ? '+' : ''}${contribution.toFixed(3)}`;
    if (contribution < 0) value.classList.add('red');
    const bar = document.createElement('i');
    bar.style.setProperty('--w', `${Math.max(3, Math.abs(contribution) / maximum * 100)}%`);
    if (contribution < 0) bar.classList.add('negative');
    row.append(value, bar);
    container.append(row);
  }
  if (!validFactors.length) {
    container.textContent = 'Per-input explanation is not available for this model.';
  }
}

apiForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = apiForm.querySelector('button[type="submit"]');
  if (!PLACEWISE_API) {
    alert('The prediction API is not configured for this site. Set PLACEWISE_API in frontend/config.js to your deployed FastAPI URL.');
    return;
  }
  const raw = Object.fromEntries(new FormData(apiForm));
  const payload = { cgpa: Number(raw.cgpa), internships_count: Number(raw.internships), projects_count: Number(raw.projects), certifications_count: Number(raw.certifications), coding_skill_score: Number(raw.coding), aptitude_score: Number(raw.aptitude), communication_skill_score: Number(raw.communication), mock_interview_score: Number(raw.mock), attendance_percentage: Number(raw.attendance), backlogs: Number(raw.backlogs) };
  button.disabled = true; button.textContent = 'Calculating…';
  try {
    const token = localStorage.getItem('placewise_token');
    const headers = { 'Content-Type': 'application/json' };
    const endpoint = token ? '/api/me/predict' : '/api/predict';
    if (token) headers.Authorization = `Bearer ${token}`;
    const response = await fetch(`${PLACEWISE_API}${endpoint}`, { method: 'POST', headers, body: JSON.stringify(payload) });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail || `Prediction API returned HTTP ${response.status}`);
    }
    const result = await response.json();
    renderFactors(result.factors);
    const probabilityAvailable = result.probability_supported
      && Number.isFinite(Number(result.probability));
    const label = result.label === 'Placed' ? 'Likely Placed' : 'Likely Not Placed';
    const badge = document.querySelector('.result-top .success');
    badge.textContent = label;
    badge.classList.toggle('success', result.label === 'Placed');
    badge.classList.toggle('status-warning', result.label !== 'Placed');
    if (probabilityAvailable) {
      const probability = Math.round(Number(result.probability) * 100);
      document.querySelector('#donut').style.setProperty('--v', probability);
      document.querySelector('#prob').innerHTML = `${probability}%<em>PROBABILITY</em>`;
      document.querySelector('#result-copy').textContent =
        `This profile has a ${probability}% calibrated estimated chance of placement.`;
    } else {
      document.querySelector('#donut').style.setProperty('--v', 0);
      document.querySelector('#prob').innerHTML = '—<em>NOT SHOWN</em>';
      document.querySelector('#result-copy').textContent =
        `${label}. A probability is hidden because calibration was not supported.`;
    }
    button.disabled = false; button.textContent = 'Predict →';
    location.hash = '#result';
  } catch (error) {
    button.disabled = false; button.textContent = 'Predict →';
    const message = error instanceof TypeError
      ? 'Cannot reach the prediction API. Check its public URL, that the API is running, and that CORS allows this site.'
      : error.message;
    alert(message);
  }
});

const loginForm = document.querySelector('#login-form');
loginForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const message = document.querySelector('#auth-message');
  if (!PLACEWISE_API) {
    message.textContent = 'Sign-in is unavailable because the deployed API URL is not configured.';
    return;
  }
  try {
    const response = await fetch(`${PLACEWISE_API}/auth/login`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.fromEntries(new FormData(loginForm))) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Login failed');
    localStorage.setItem('placewise_token', result.access_token);
    message.textContent = 'Signed in successfully. Saved predictions are enabled.';
  } catch (error) {
    message.textContent = error instanceof TypeError
      ? 'Cannot reach the sign-in API. Check its public URL, that the API is running, and that CORS allows this site.'
      : error.message;
  }
});
