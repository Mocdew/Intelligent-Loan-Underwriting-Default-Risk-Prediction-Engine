/**
 * Can I borrow.ai - Frontend Application Logic & Multi-Model Controller
 */

// Application State
let selectedModel = 'logistic_regression';
let probabilityChart = null;
let importanceChart = null;
let currentPredictionResult = null;
let sampleRecords = [];
let batchData = [];
let tableFilterStatus = 'all';
let whatIfDebounceTimer = null;

// DOM Initialization
document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initFormSync();
    initCharts();
    loadModelMetadata();
    loadSamples();

    // Initial evaluation with default model
    evaluateCurrentForm();
    initWhatIfListeners();
});

/* ==========================================================================
   Model Switcher
   ========================================================================== */
function onModelChange() {
    const selector = document.getElementById('activeModelSelector');
    selectedModel = selector.value;

    const badgeText = document.getElementById('modelBadgeText');
    if (badgeText) {
        badgeText.textContent = selectedModel === 'logistic_regression' 
            ? 'Logistic Regression Active' 
            : 'LightGBM Active';
    }

    // Refresh active prediction, simulation, and explorer charts
    evaluateCurrentForm();
    runSimulation();
    loadModelMetadata();
}

/* ==========================================================================
   Tabs Management
   ========================================================================== */
function initTabs() {
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetTab = btn.getAttribute('data-tab');

            tabButtons.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            btn.classList.add('active');
            const content = document.getElementById(targetTab);
            if (content) content.classList.add('active');

            if (targetTab === 'what-if-sandbox') {
                syncWhatIfFromForm();
            } else if (targetTab === 'model-explorer' && importanceChart) {
                importanceChart.resize();
            }
        });
    });
}

/* ==========================================================================
   Form Input Sync & Validation
   ========================================================================== */
function initFormSync() {
    const dtiSlider = document.getElementById('dtiSlider');
    const dtiRatio = document.getElementById('dtiRatio');
    const creditScoreInput = document.getElementById('creditScore');
    const creditScoreIndicator = document.getElementById('creditScoreIndicator');
    const loanForm = document.getElementById('loanForm');

    // DTI Slider <-> Input Sync
    if (dtiSlider && dtiRatio) {
        dtiSlider.addEventListener('input', (e) => {
            dtiRatio.value = parseFloat(e.target.value).toFixed(2);
        });
        dtiRatio.addEventListener('input', (e) => {
            dtiSlider.value = e.target.value;
        });
    }

    // Credit score label helper
    if (creditScoreInput && creditScoreIndicator) {
        creditScoreInput.addEventListener('input', (e) => {
            const score = parseInt(e.target.value) || 0;
            if (score >= 740) {
                creditScoreIndicator.textContent = 'Very Good / Exceptional (740+)';
                creditScoreIndicator.style.color = '#10b981';
            } else if (score >= 670) {
                creditScoreIndicator.textContent = 'Good (670-739)';
                creditScoreIndicator.style.color = '#34d399';
            } else if (score >= 580) {
                creditScoreIndicator.textContent = 'Fair (580-669)';
                creditScoreIndicator.style.color = '#f59e0b';
            } else {
                creditScoreIndicator.textContent = 'Poor (< 580)';
                creditScoreIndicator.style.color = '#ef4444';
            }
        });
    }

    // Form Submission
    if (loanForm) {
        loanForm.addEventListener('submit', (e) => {
            e.preventDefault();
            evaluateCurrentForm();
        });
    }
}

/* ==========================================================================
   Prediction API & Verdict Rendering
   ========================================================================== */
async function evaluateCurrentForm() {
    const payload = {
        ...getFormData(),
        model_type: selectedModel
    };
    const loadingCard = document.getElementById('resultsLoading');
    const verdictCard = document.getElementById('verdictCard');

    if (loadingCard) loadingCard.classList.remove('hidden');

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const data = await response.json();
        if (data.status === 'success') {
            currentPredictionResult = data.result;
            renderVerdict(data.result);
        } else {
            alert('Prediction error: ' + (data.error || 'Unknown error'));
        }
    } catch (err) {
        console.error('API Error:', err);
    } finally {
        if (loadingCard) loadingCard.classList.add('hidden');
    }
}

function getFormData() {
    const form = document.getElementById('loanForm');
    const formData = new FormData(form);
    const obj = {};
    formData.forEach((value, key) => {
        obj[key] = value;
    });
    return obj;
}

function renderVerdict(result) {
    const verdictCard = document.getElementById('verdictCard');
    const riskTierBadge = document.getElementById('riskTierBadge');
    const verdictTitle = document.getElementById('verdictTitle');
    const verdictDesc = document.getElementById('verdictDesc');
    const defaultProbText = document.getElementById('defaultProbText');
    const riskProgressBar = document.getElementById('riskProgressBar');
    const evaluationTime = document.getElementById('evaluationTime');

    // Metrics
    const estPayment = document.getElementById('estPayment');
    const ptiRatio = document.getElementById('ptiRatio');
    const ltiRatio = document.getElementById('ltiRatio');
    const dtiDisplay = document.getElementById('dtiDisplay');
    const factorsList = document.getElementById('factorsList');

    if (!verdictCard) return;

    // Reset tier classes
    verdictCard.className = 'card verdict-card';
    riskTierBadge.className = 'badge';

    if (result.risk_color === 'success') {
        riskTierBadge.classList.add('success');
    } else if (result.risk_color === 'warning' || result.risk_color === 'caution') {
        verdictCard.classList.add('warning-tier');
        riskTierBadge.classList.add('warning');
    } else {
        verdictCard.classList.add('danger-tier');
        riskTierBadge.classList.add('danger');
    }

    riskTierBadge.textContent = `${result.model_used || 'AI'}: ${result.risk_tier}`;
    verdictTitle.textContent = result.verdict;
    verdictDesc.textContent = result.verdict_desc;
    defaultProbText.textContent = `${result.default_probability}%`;
    riskProgressBar.style.width = `${Math.min(result.default_probability, 100)}%`;
    evaluationTime.textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

    // Financial Metrics
    if (result.financial_metrics) {
        estPayment.textContent = `$${result.financial_metrics.estimated_monthly_payment.toLocaleString()} /mo`;
        ptiRatio.textContent = `${result.financial_metrics.payment_to_income_ratio}%`;
        ltiRatio.textContent = `${result.financial_metrics.loan_to_income_ratio}%`;
        dtiDisplay.textContent = `${result.financial_metrics.dti_ratio}%`;
    }

    // Key Drivers
    factorsList.innerHTML = '';
    if (result.key_factors && result.key_factors.length > 0) {
        result.key_factors.forEach(f => {
            const li = document.createElement('li');
            li.className = `factor-item ${f.type}`;
            li.innerHTML = `<span class="icon">${f.type === 'positive' ? '✓' : '⚠️'}</span><span>${f.text}</span>`;
            factorsList.appendChild(li);
        });
    } else {
        factorsList.innerHTML = '<li class="factor-item positive"><span class="icon">✓</span><span>Standard financial profile metrics.</span></li>';
    }

    // Update Doughnut Chart
    updateProbabilityChart(result.safe_probability, result.default_probability);
}

/* ==========================================================================
   Chart.js Visualizations
   ========================================================================== */
function initCharts() {
    const ctx = document.getElementById('probabilityChart');
    if (ctx) {
        probabilityChart = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['Safe / Approved', 'Default Risk'],
                datasets: [{
                    data: [85, 15],
                    backgroundColor: ['#10b981', '#ef4444'],
                    borderWidth: 0,
                    hoverOffset: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: function (ctx) {
                                return ` ${ctx.label}: ${ctx.raw}%`;
                            }
                        }
                    }
                },
                cutout: '72%'
            }
        });
    }
}

function updateProbabilityChart(safeProb, defaultProb) {
    if (probabilityChart) {
        probabilityChart.data.datasets[0].data = [safeProb, defaultProb];
        probabilityChart.update();
    }
}

/* ==========================================================================
   Archetype Presets & Sample Loader
   ========================================================================== */
const PRESETS = {
    prime: {
        Age: 48, Education: "Master's", MaritalStatus: "Married", EmploymentType: "Full-time",
        MonthsEmployed: 96, Income: 135000, CreditScore: 785, NumCreditLines: 3,
        DTIRatio: 0.19, LoanAmount: 40000, InterestRate: 5.2, LoanTerm: "36",
        LoanPurpose: "Home", HasMortgage: "No", HasDependents: "No", HasCoSigner: "No"
    },
    homebuyer: {
        Age: 33, Education: "Bachelor's", MaritalStatus: "Married", EmploymentType: "Full-time",
        MonthsEmployed: 48, Income: 92000, CreditScore: 710, NumCreditLines: 2,
        DTIRatio: 0.32, LoanAmount: 65000, InterestRate: 6.8, LoanTerm: "48",
        LoanPurpose: "Home", HasMortgage: "No", HasDependents: "Yes", HasCoSigner: "Yes"
    },
    graduate: {
        Age: 24, Education: "Bachelor's", MaritalStatus: "Single", EmploymentType: "Full-time",
        MonthsEmployed: 14, Income: 48000, CreditScore: 660, NumCreditLines: 2,
        DTIRatio: 0.28, LoanAmount: 15000, InterestRate: 10.5, LoanTerm: "36",
        LoanPurpose: "Education", HasMortgage: "No", HasDependents: "No", HasCoSigner: "Yes"
    },
    highrisk: {
        Age: 22, Education: "High School", MaritalStatus: "Single", EmploymentType: "Unemployed",
        MonthsEmployed: 2, Income: 20000, CreditScore: 430, NumCreditLines: 4,
        DTIRatio: 0.82, LoanAmount: 85000, InterestRate: 23.5, LoanTerm: "60",
        LoanPurpose: "Business", HasMortgage: "Yes", HasDependents: "Yes", HasCoSigner: "No"
    }
};

function applyPreset(presetKey) {
    const data = PRESETS[presetKey];
    if (!data) return;
    populateForm(data);
    evaluateCurrentForm();
}

function populateForm(data) {
    for (const [key, val] of Object.entries(data)) {
        if (key === 'HasMortgage' || key === 'HasDependents' || key === 'HasCoSigner') {
            const radio = document.querySelector(`input[name="${key}"][value="${val}"]`);
            if (radio) radio.checked = true;
        } else {
            const field = document.getElementById(key.charAt(0).toLowerCase() + key.slice(1)) || document.querySelector(`[name="${key}"]`);
            if (field) {
                field.value = val;
                field.dispatchEvent(new Event('input'));
            }
        }
    }
}

async function loadSamples() {
    try {
        const res = await fetch('/api/sample-records');
        const data = await res.json();
        if (data.status === 'success') {
            sampleRecords = data.samples;
        }
    } catch (e) {
        console.error('Error loading samples:', e);
    }
}

function loadRandomSample() {
    if (!sampleRecords || sampleRecords.length === 0) {
        alert('No sample records loaded yet.');
        return;
    }
    const rand = sampleRecords[Math.floor(Math.random() * sampleRecords.length)];
    populateForm(rand);
    evaluateCurrentForm();
}

/* ==========================================================================
   TAB 2: What-If Scenario Simulator
   ========================================================================== */
function initWhatIfListeners() {
    const inputs = ['simIncome', 'simLoan', 'simRate', 'simCredit', 'simDti'];
    inputs.forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener('input', () => {
                updateSimDisplayLabels();
                debouncedSimulate();
            });
        }
    });
}

function updateSimCosigner(val) {
    document.getElementById('simCosignerVal').textContent = val;
    debouncedSimulate();
}

function updateSimDisplayLabels() {
    document.getElementById('simIncomeVal').textContent = `$${parseInt(document.getElementById('simIncome').value).toLocaleString()}`;
    document.getElementById('simLoanVal').textContent = `$${parseInt(document.getElementById('simLoan').value).toLocaleString()}`;
    document.getElementById('simRateVal').textContent = `${parseFloat(document.getElementById('simRate').value).toFixed(1)}%`;
    document.getElementById('simCreditVal').textContent = document.getElementById('simCredit').value;
    document.getElementById('simDtiVal').textContent = `${Math.round(parseFloat(document.getElementById('simDti').value) * 100)}%`;
}

function syncWhatIfFromForm() {
    const formData = getFormData();
    document.getElementById('simIncome').value = formData.Income || 85000;
    document.getElementById('simLoan').value = formData.LoanAmount || 35000;
    document.getElementById('simRate').value = formData.InterestRate || 8.5;
    document.getElementById('simCredit').value = formData.CreditScore || 710;
    document.getElementById('simDti').value = formData.DTIRatio || 0.28;

    const cosignerVal = formData.HasCoSigner || 'No';
    const radio = document.querySelector(`input[name="simCoSigner"][value="${cosignerVal}"]`);
    if (radio) radio.checked = true;
    document.getElementById('simCosignerVal').textContent = cosignerVal;

    updateSimDisplayLabels();
    runSimulation();
}

function debouncedSimulate() {
    clearTimeout(whatIfDebounceTimer);
    whatIfDebounceTimer = setTimeout(runSimulation, 150);
}

async function runSimulation() {
    const baseForm = getFormData();
    const simPayload = {
        ...baseForm,
        model_type: selectedModel,
        Income: parseFloat(document.getElementById('simIncome').value),
        LoanAmount: parseFloat(document.getElementById('simLoan').value),
        InterestRate: parseFloat(document.getElementById('simRate').value),
        CreditScore: parseFloat(document.getElementById('simCredit').value),
        DTIRatio: parseFloat(document.getElementById('simDti').value),
        HasCoSigner: document.querySelector('input[name="simCoSigner"]:checked')?.value || 'No'
    };

    try {
        const res = await fetch('/api/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(simPayload)
        });
        const data = await res.json();
        if (data.status === 'success') {
            renderSimOutcome(data.result);
        }
    } catch (e) {
        console.error('Simulation error:', e);
    }
}

function renderSimOutcome(result) {
    const simDefaultProb = document.getElementById('simDefaultProb');
    const simRiskBadge = document.getElementById('simRiskBadge');
    const simMonthlyPayment = document.getElementById('simMonthlyPayment');
    const simPti = document.getElementById('simPti');
    const simRiskShift = document.getElementById('simRiskShift');
    const simAdviceCard = document.getElementById('simAdviceCard');

    simDefaultProb.textContent = `${result.default_probability}%`;
    simRiskBadge.textContent = `${result.risk_tier} / ${result.verdict}`;
    simRiskBadge.className = `badge ${result.risk_color}`;

    if (result.financial_metrics) {
        simMonthlyPayment.textContent = `$${result.financial_metrics.estimated_monthly_payment.toLocaleString()} /mo`;
        simPti.textContent = `${result.financial_metrics.payment_to_income_ratio}%`;
    }

    // Delta comparison with current baseline
    if (currentPredictionResult) {
        const delta = result.default_probability - currentPredictionResult.default_probability;
        if (Math.abs(delta) < 0.1) {
            simRiskShift.textContent = '0.0% (Equal to Baseline)';
            simRiskShift.className = 'neutral';
        } else if (delta < 0) {
            simRiskShift.textContent = `▼ ${Math.abs(delta).toFixed(1)}% Risk Reduction`;
            simRiskShift.className = 'improved';
        } else {
            simRiskShift.textContent = `▲ +${delta.toFixed(1)}% Risk Increase`;
            simRiskShift.className = 'worsened';
        }
    }

    // Dynamic Underwriting Advice
    if (result.default_probability < 25) {
        simAdviceCard.innerHTML = `💡 <strong>Strong Financial Profile (${result.model_used}):</strong> Low default risk (${result.default_probability}%). Premium terms and lowest available rates apply.`;
    } else if (result.default_probability < 50) {
        simAdviceCard.innerHTML = `⚠️ <strong>Moderate Leverage (${result.model_used}):</strong> Acceptable risk (${result.default_probability}%). Consider a slightly lower loan amount or adding a verified co-signer to secure optimal rate terms.`;
    } else {
        simAdviceCard.innerHTML = `🚨 <strong>Underwriting Concern (${result.model_used}):</strong> Elevated default likelihood (${result.default_probability}%). High debt burden or low credit score triggers automated denial thresholds.`;
    }
}

/* ==========================================================================
   TAB 3: Batch CSV Scoring
   ========================================================================== */
async function loadBatchSamples(count = 20) {
    if (!sampleRecords || sampleRecords.length === 0) {
        await loadSamples();
    }
    const samplesToScore = sampleRecords.slice(0, count);
    executeBatchScore(samplesToScore);
}

async function handleCsvUpload(event) {
    const file = event.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);
    formData.append('model_type', selectedModel);

    try {
        const res = await fetch('/api/predict-batch', {
            method: 'POST',
            body: formData
        });
        const data = await res.json();
        if (data.status === 'success') {
            renderBatchResults(data);
        } else {
            alert('Batch scoring error: ' + (data.error || 'Failed to parse CSV'));
        }
    } catch (e) {
        console.error('Batch CSV error:', e);
    }
}

async function executeBatchScore(records) {
    try {
        const res = await fetch('/api/predict-batch', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ records, model_type: selectedModel })
        });
        const data = await res.json();
        if (data.status === 'success') {
            renderBatchResults(data);
        }
    } catch (e) {
        console.error('Batch scoring error:', e);
    }
}

function renderBatchResults(batchResponse) {
    batchData = batchResponse.results || [];
    const summary = batchResponse.summary || {};

    // Summary Cards
    document.getElementById('batchStatsRow').classList.remove('hidden');
    document.getElementById('batchTotalCount').textContent = summary.total || 0;
    document.getElementById('batchSafeCount').textContent = summary.safe_count || 0;
    document.getElementById('batchDefaultCount').textContent = summary.default_count || 0;
    document.getElementById('batchDefaultRate').textContent = `${summary.default_rate || 0}%`;

    renderBatchTableRows(batchData);
}

function renderBatchTableRows(items) {
    const tbody = document.getElementById('batchTableBody');
    tbody.innerHTML = '';

    if (!items || items.length === 0) {
        tbody.innerHTML = '<tr><td colspan="9" class="empty-msg">No matching records found.</td></tr>';
        return;
    }

    items.forEach(r => {
        const tr = document.createElement('tr');
        const isSafe = r.prediction === 0;
        tr.innerHTML = `
            <td><code>${r.id}</code></td>
            <td>${r.age || '-'}</td>
            <td>$${r.income ? Number(r.income).toLocaleString() : '-'}</td>
            <td>$${r.loan_amount ? Number(r.loan_amount).toLocaleString() : '-'}</td>
            <td>${r.credit_score || '-'}</td>
            <td>${r.interest_rate ? Number(r.interest_rate).toFixed(1) + '%' : '-'}</td>
            <td>${r.education || '-'}</td>
            <td><strong>${r.default_prob}%</strong></td>
            <td><span class="status-tag ${isSafe ? 'safe' : 'danger'}">${r.status}</span></td>
        `;
        tbody.appendChild(tr);
    });
}

function setTableFilter(status, btn) {
    tableFilterStatus = status;
    document.querySelectorAll('.filter-pill').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    filterBatchTable();
}

function filterBatchTable() {
    const query = (document.getElementById('tableSearch')?.value || '').toLowerCase();
    const filtered = batchData.filter(r => {
        const matchesQuery = (r.id || '').toLowerCase().includes(query) || (r.status || '').toLowerCase().includes(query);
        const matchesStatus = tableFilterStatus === 'all' || 
            (tableFilterStatus === 'Safe' && r.prediction === 0) ||
            (tableFilterStatus === 'Default' && r.prediction === 1);
        return matchesQuery && matchesStatus;
    });
    renderBatchTableRows(filtered);
}

/* ==========================================================================
   TAB 4: Model Explorer & Metadata
   ========================================================================== */
async function loadModelMetadata() {
    try {
        const res = await fetch(`/api/model-info?model=${selectedModel}`);
        const data = await res.json();
        if (data.status === 'online' && data.model_details) {
            const details = data.model_details;
            
            // Update Spec elements
            const specModelName = document.getElementById('specModelName');
            const specModelType = document.getElementById('specModelType');
            const importanceTitle = document.getElementById('importanceTitle');
            const importanceDesc = document.getElementById('importanceDesc');

            if (specModelName) specModelName.textContent = details.name;
            if (specModelType) specModelType.textContent = details.type;

            if (selectedModel === 'logistic_regression') {
                if (importanceTitle) importanceTitle.textContent = 'Logistic Regression Feature Coefficients (Standardized)';
                if (importanceDesc) importanceDesc.textContent = 'Positive values increase default odds; negative values reduce default risk.';
            } else {
                if (importanceTitle) importanceTitle.textContent = 'LightGBM Split-Based Feature Importance';
                if (importanceDesc) importanceDesc.textContent = 'Frequency of decision tree splits made by each feature across all boosted trees.';
            }

            renderFeatureImportanceChart(details.weights, selectedModel);

            if (data.dataset_summary) {
                const s = data.dataset_summary;
                if (document.getElementById('metaAvgIncome') && s.avg_income) {
                    document.getElementById('metaAvgIncome').textContent = `$${s.avg_income.toLocaleString()}`;
                    document.getElementById('metaAvgCredit').textContent = s.avg_credit_score;
                    document.getElementById('metaAvgRate').textContent = `${s.avg_interest_rate}%`;
                    document.getElementById('metaDefaultRate').textContent = `${s.default_rate}%`;
                }
            }
        }
    } catch (e) {
        console.error('Error fetching model info:', e);
    }
}

function renderFeatureImportanceChart(weightsObj, modelType) {
    const canvas = document.getElementById('importanceChart');
    if (!canvas || !weightsObj) return;

    if (importanceChart) {
        importanceChart.destroy();
    }

    const entries = Object.entries(weightsObj)
        .map(([name, val]) => ({ name, score: val.score }))
        .sort((a, b) => Math.abs(b.score) - Math.abs(a.score));

    const labels = entries.map(e => e.name);
    const dataScores = entries.map(e => e.score);
    const backgroundColors = dataScores.map(val => 
        modelType === 'logistic_regression' 
            ? (val > 0 ? 'rgba(239, 68, 68, 0.8)' : 'rgba(16, 185, 129, 0.8)')
            : 'rgba(59, 130, 246, 0.8)'
    );

    const ctx = canvas.getContext('2d');
    importanceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: modelType === 'logistic_regression' ? 'Standardized Coefficient' : 'LightGBM Tree Splits',
                data: dataScores,
                backgroundColor: backgroundColors,
                borderWidth: 0,
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function (ctx) {
                            return modelType === 'logistic_regression'
                                ? ` Coefficient: ${ctx.raw} (${ctx.raw > 0 ? 'Increases Risk' : 'Reduces Risk'})`
                                : ` Importance Splits: ${ctx.raw}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#94a3b8' }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#f1f5f9', font: { family: "'JetBrains Mono', monospace", size: 11 } }
                }
            }
        }
    });
}
