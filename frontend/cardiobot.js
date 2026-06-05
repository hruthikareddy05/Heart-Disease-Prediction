const OPENROUTER_API_KEY = '<YOUR_OPENROUTER_API_KEY>'; // replace with your own key or load it securely
const OPENROUTER_MODEL   = 'openai/gpt-4o-mini';

function buildSystemPrompt() {
  const get = id => { const el = document.getElementById(id); return el ? el.value : ''; };

  const age        = get('age')        || 'Unknown';
  const gender     = get('gender') === '1' ? 'Male' : get('gender') === '0' ? 'Female' : 'Unknown';
  const height     = get('height')     || 'Unknown';
  const weight     = get('weight')     || 'Unknown';
  const bmi        = document.getElementById('bmiVal')?.textContent || 'Unknown';
  const bmiCat     = document.getElementById('bmiCat')?.textContent || '';
  const activity   = document.getElementById('activity')?.selectedOptions[0]?.text || 'Unknown';
  const smoking    = document.getElementById('smoking')?.selectedOptions[0]?.text  || 'Unknown';
  const alcohol    = document.getElementById('alcohol')?.selectedOptions[0]?.text  || 'Unknown';
  const sleep      = document.getElementById('sleep')?.selectedOptions[0]?.text    || 'Unknown';
  const stress     = get('stress')     || 'Unknown';
  const dietDesc   = get('dietDesc')   || 'Not provided';
  const meals      = get('meals')      || 'Unknown';
  const systolic   = get('systolic')   || 'Unknown';
  const diastolic  = get('diastolic')  || 'Unknown';
  const heartRate  = get('heartRate')  || 'Unknown';
  const maxHR      = get('maxHR')      || 'Unknown';
  const bloodSugar = get('bloodSugar') || 'Unknown';
  const cholesterol= get('cholesterol')|| 'Unknown';
  const oldpeak    = get('oldpeak')    || 'Unknown';
  const medications= get('medications')|| 'None listed';

  const cpType     = document.getElementById('cpType')?.selectedOptions[0]?.text   || 'Unknown';
  const restecg    = document.getElementById('restecg')?.selectedOptions[0]?.text  || 'Unknown';
  const slope      = document.getElementById('slope')?.selectedOptions[0]?.text    || 'Unknown';
  const ca         = get('ca');
  const thal       = document.getElementById('thal')?.selectedOptions[0]?.text     || 'Unknown';

  const highRisk   = Array.from(document.querySelectorAll('#highRiskFoods .toggle-btn.selected')).map(b=>b.textContent.trim()).join(', ') || 'None';
  const healthy    = Array.from(document.querySelectorAll('#healthyFoods .toggle-btn.selected')).map(b=>b.textContent.trim()).join(', ') || 'None';
  const diagnoses  = Array.from(document.querySelectorAll('#diagnoses .toggle-btn.selected')).map(b=>b.textContent.trim()).join(', ') || 'None';
  const hereditary = Array.from(document.querySelectorAll('#hereditary .toggle-btn.selected')).map(b=>b.textContent.trim()).join(', ') || 'None';
  const dietType   = Array.from(document.querySelectorAll('#dietType .toggle-btn.selected')).map(b=>b.textContent.trim()).join(', ') || 'Unknown';

  const symptoms = ['sym_chest','sym_breath','sym_dizzy','sym_fatigue','sym_sweat','sym_nausea','sym_palpitations','sym_swelling']
    .filter(id => document.getElementById(id)?.classList.contains('selected'))
    .map(id => ({
      sym_chest:'Chest Pain', sym_breath:'Shortness of Breath', sym_dizzy:'Dizziness',
      sym_fatigue:'Fatigue', sym_sweat:'Sweating', sym_nausea:'Nausea',
      sym_palpitations:'Palpitations', sym_swelling:'Leg Swelling'
    }[id]))
    .join(', ') || 'None';

  let riskSection = 'Risk assessment not yet completed.';
  if (predictionResult) {
    const topFactors = (predictionResult.top_factors || []).slice(0, 5).map(f => f.label).join(', ') || 'N/A';
    riskSection = `
RISK RESULT:
  Score        : ${predictionResult.risk_score}%
  Level        : ${predictionResult.risk_level}
  Prediction   : ${predictionResult.prediction === 1 ? 'Heart disease likely' : 'Low risk'}
  Model        : ${predictionResult.model_name}
  Top Factors  : ${topFactors}
  Message      : ${predictionResult.message || ''}`;
  }

  return `You are CardioBot, a concise AI heart health assistant inside the CardioSense app.
You have the patient's full profile below. Use it to give short, personalised answers.
Rules: 1-3 sentences max. No bullet lists unless asked. Always end with "Consult a doctor for diagnosis."
Never make a definitive diagnosis.

═══ PATIENT PROFILE ═══

PERSONAL:
  Age: ${age} | Gender: ${gender} | Height: ${height} cm | Weight: ${weight} kg
  BMI: ${bmi} (${bmiCat})

LIFESTYLE:
  Activity   : ${activity}
  Smoking    : ${smoking}
  Alcohol    : ${alcohol}
  Sleep      : ${sleep}
  Stress     : ${stress}/10

DIET:
  Type       : ${dietType}
  Meals/day  : ${meals}
  Description: ${dietDesc}
  High-risk foods  : ${highRisk}
  Heart-healthy foods: ${healthy}

SYMPTOMS REPORTED: ${symptoms}
Anxiety/Depression: ${ynState['anx'] || 'Unknown'}

VITALS:
  Blood Pressure : ${systolic}/${diastolic} mmHg
  Resting HR     : ${heartRate} bpm | Max HR: ${maxHR} bpm
  Blood Sugar    : ${bloodSugar} mg/dL
  Cholesterol    : ${cholesterol} mg/dL
  ST Depression  : ${oldpeak} | Chest Pain Type: ${cpType}
  Resting ECG    : ${restecg} | ST Slope: ${slope}
  Major Vessels  : ${ca} | Thalassemia: ${thal}

DIAGNOSES: ${diagnoses}
FAMILY HISTORY: Heart disease — ${ynState['fh'] || 'Unknown'} | Hereditary: ${hereditary}
MEDICATIONS: ${medications}
Exercise-induced angina: ${ynState['exang'] || 'Unknown'}

${riskSection}
═══════════════════════`;
}

async function sendChat() {
  const input = document.getElementById('chatInput');
  const msg = input.value.trim();
  if (!msg) return;

  input.value = '';
  appendMsg('user', msg);
  document.getElementById('quickReplies').style.display = 'none';
  chatHistory.push({ role: 'user', content: msg });

  const typingEl = document.createElement('div');
  typingEl.className = 'msg bot';
  typingEl.id = 'typing';
  typingEl.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>';
  document.getElementById('chatMessages').appendChild(typingEl);
  scrollChat();

  try {
    const resp = await fetch('https://openrouter.ai/api/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${OPENROUTER_API_KEY}`,
        'HTTP-Referer': window.location.href,
        'X-Title': 'CardioSense'
      },
      body: JSON.stringify({
        model: OPENROUTER_MODEL,
        max_tokens: 200,
        temperature: 0.5,
        messages: [
          { role: 'system', content: buildSystemPrompt() },
          ...chatHistory.slice(-10)
        ]
      })
    });

    const data = await resp.json();

    if (data.error) throw new Error(data.error.message || JSON.stringify(data.error));

    const reply = data.choices?.[0]?.message?.content?.trim() || '';
    if (!reply) throw new Error('Empty response');

    document.getElementById('typing')?.remove();
    chatHistory.push({ role: 'assistant', content: reply });
    appendMsg('bot', reply);

  } catch (err) {
    document.getElementById('typing')?.remove();
    console.error('CardioBot error:', err);
    const msg = err.message || '';

    if (msg.includes('401') || msg.includes('authentication') || msg.includes('API key')) {
      appendMsg('bot', '❌ Invalid API key. Update OPENROUTER_API_KEY in cardiobot.js.');
    } else if (msg.includes('429')) {
      appendMsg('bot', '⏳ Rate limit hit. Please wait a moment and try again.');
    } else if (msg.includes('fetch') || msg.includes('network') || msg.includes('Failed')) {
      appendMsg('bot', '🌐 Network error. Check your connection and try again.');
    } else {
      appendMsg('bot', `⚠️ ${msg || 'Something went wrong. Please try again.'}`);
    }
  }
}

function sendQuick(q) {
  document.getElementById('chatInput').value = q;
  sendChat();
}

function appendMsg(role, text) {
  const c = document.getElementById('chatMessages');
  const d = document.createElement('div');
  d.className = 'msg ' + role;
  const t = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  d.innerHTML = `<div class="msg-bubble">${text}</div><div class="msg-time">${t}</div>`;
  c.appendChild(d);
  scrollChat();
}

function scrollChat() {
  const c = document.getElementById('chatMessages');
  c.scrollTop = c.scrollHeight;
}

function toggleChat() {
  chatOpen = !chatOpen;
  document.getElementById('chatPanel').className = 'chat-panel' + (chatOpen ? ' open' : '');
}

function openChat() {
  chatOpen = true;
  document.getElementById('chatPanel').className = 'chat-panel open';
}