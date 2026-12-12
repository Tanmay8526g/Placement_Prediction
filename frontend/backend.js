/* API bridge: replaces the demo handlers when the FastAPI service is available. */
const PLACEWISE_API = window.PLACEWISE_API || 'http://localhost:8000';
const oldForm = document.querySelector('#form');
const apiForm = oldForm.cloneNode(true);
oldForm.replaceWith(apiForm);
apiForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = apiForm.querySelector('button[type=submit]');
  const raw = Object.fromEntries(new FormData(apiForm));
  const payload = { cgpa: Number(raw.cgpa), internships_count: Number(raw.internships), projects_count: Number(raw.projects), certifications_count: Number(raw.certifications), coding_skill_score: Number(raw.coding), aptitude_score: Number(raw.aptitude), communication_skill_score: Number(raw.communication), mock_interview_score: Number(raw.mock), attendance_percentage: Number(raw.attendance), backlogs: Number(raw.backlogs) };
  button.disabled = true; button.textContent = 'Calculating…';
  try {
    const token = localStorage.getItem('placewise_token');
    const headers = { 'Content-Type': 'application/json' };
    const endpoint = token ? '/api/me/predict' : '/api/predict';
    if (token) headers.Authorization = `Bearer ${token}`;
    const response = await fetch(`${PLACEWISE_API}${endpoint}`, { method: 'POST', headers, body: JSON.stringify(payload) });
    if (!response.ok) throw new Error('Backend unavailable');
    const result = await response.json();
    const probability = Math.round(Number(result.probability) * 100);
    document.querySelector('#donut').style.setProperty('--v', probability);
    document.querySelector('#prob').innerHTML = `${probability}%<em>PROBABILITY</em>`;
    document.querySelector('#result-copy').textContent = `This profile has a ${probability}% estimated chance of placement.`;
    location.hash = '#result';
  } catch (_) {
    button.disabled = false; button.textContent = 'Predict →';
    alert('The FastAPI backend is not running. Start it with: uvicorn backend.main:app --reload');
  }
});

const loginForm = document.querySelector('#login-form');
loginForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const message = document.querySelector('#auth-message');
  try {
    const response = await fetch(`${PLACEWISE_API}/auth/login`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Object.fromEntries(new FormData(loginForm))) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Login failed');
    localStorage.setItem('placewise_token', result.access_token);
    message.textContent = 'Signed in successfully. Saved predictions are enabled.';
  } catch (error) {
    message.textContent = error.message === 'Failed to fetch' ? 'Start the FastAPI backend to sign in.' : error.message;
  }
});
