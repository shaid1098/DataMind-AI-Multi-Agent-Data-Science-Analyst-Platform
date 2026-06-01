/**
 * DATAMIND AI: CLIENT HANDLER
 * State Management, Interactive Plotting, Chat Integrations, and Dynamic Auto ML.
 */

// Core Application State
const state = {
    sessionId: null,
    filename: null,
    columns: [],
    dfSummary: null,
    activeChart: null,
    trainedModelInfo: null
};

/**
 * Wrapper around fetch() with timeout support to prevent indefinite hanging.
 * Default 120 seconds (ML training can be slow on free tiers).
 */
function fetchWithTimeout(url, options = {}, timeoutMs = 120000) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
    
    return fetch(url, { ...options, signal: controller.signal })
        .then(response => {
            clearTimeout(timeoutId);
            return response;
        })
        .catch(err => {
            clearTimeout(timeoutId);
            if (err.name === 'AbortError') {
                throw new Error('Request timed out. The server may be starting up or processing a large dataset. Please try again.');
            }
            throw new Error('Network error: Could not connect to the server. Please check if the backend is running.');
        });
}

// DOM Elements
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const activeFileIndicator = document.getElementById('active-file-indicator');
const activeFilename = document.getElementById('active-filename');
const resetDatasetBtn = document.getElementById('reset-dataset-btn');
const datasetStatsCard = document.getElementById('dataset-stats-card');
const statRows = document.getElementById('stat-rows');
const statCols = document.getElementById('stat-cols');
const statDups = document.getElementById('stat-dups');
const schemaContainer = document.getElementById('schema-container');
const schemaList = document.getElementById('schema-list');
const openPreviewBtn = document.getElementById('open-preview-btn');
const chatFeed = document.getElementById('chat-feed');
const chatForm = document.getElementById('chat-form');
const chatInput = document.getElementById('chat-input');
const chatSubmitBtn = document.getElementById('chat-submit-btn');
const typingIndicator = document.getElementById('typing-indicator');
const quickPromptsRow = document.getElementById('quick-prompts-row');
const tabButtons = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');
const plotlyContainer = document.getElementById('plotly-chart-container');

// ML Elements
const mlTargetSelect = document.getElementById('ml-target-select');
const mlFeaturesContainer = document.getElementById('ml-features-container');
const mlTypeSelect = document.getElementById('ml-type-select');
const mlTrainForm = document.getElementById('ml-train-form');
const mlTrainBtn = document.getElementById('ml-train-btn');
const mlMetricsSection = document.getElementById('ml-metrics-section');
const mlInferenceSection = document.getElementById('ml-inference-section');
const trainedModelBadge = document.getElementById('trained-model-badge');
const trainedTargetBadge = document.getElementById('trained-target-badge');
const metricsGrid = document.getElementById('metrics-grid');
const inferenceFieldsGrid = document.getElementById('inference-fields-grid');
const mlPredictForm = document.getElementById('ml-predict-form');
const predictionOutputBox = document.getElementById('prediction-output-box');
const predictionOutputValue = document.getElementById('prediction-output-value');
const predictionProbsBox = document.getElementById('prediction-probs-box');
const predictionProbsBars = document.getElementById('prediction-probs-bars');

// Modal Elements
const previewModal = document.getElementById('preview-modal');
const closePreviewModal = document.getElementById('close-preview-modal');
const previewTheadTr = document.getElementById('preview-thead-tr');
const previewTbody = document.getElementById('preview-tbody');

// Demo Buttons
const loadSalesDemoBtn = document.getElementById('load-sales-demo');
const loadStudentDemoBtn = document.getElementById('load-student-demo');

/* ==========================================
   Initialization & Listeners
   ========================================== */
document.addEventListener('DOMContentLoaded', () => {
    // File Upload Listeners
    dropZone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', handleFileSelection);
    
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            uploadFile(e.dataTransfer.files[0]);
        }
    });

    // Reset Button
    resetDatasetBtn.addEventListener('click', resetDataset);

    // Chat Submission
    chatForm.addEventListener('submit', handleChatSubmit);

    // Tabs Control
    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            tabButtons.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            
            btn.classList.add('active');
            const contentId = btn.getAttribute('data-tab');
            document.getElementById(contentId).classList.add('active');
            
            // Relayout Plotly charts if tab size was changed
            if (contentId === 'visual-tab' && state.activeChart) {
                Plotly.Plots.resize(plotlyContainer);
            }
        });
    });

    // ML Target select exclusion
    mlTargetSelect.addEventListener('change', () => {
        const selectedTarget = mlTargetSelect.value;
        const checkboxes = mlFeaturesContainer.querySelectorAll('input[type="checkbox"]');
        checkboxes.forEach(cb => {
            if (cb.value === selectedTarget) {
                cb.checked = false;
                cb.disabled = true;
                cb.parentElement.style.opacity = '0.4';
            } else {
                cb.disabled = false;
                cb.parentElement.style.opacity = '1';
            }
        });
    });

    // Model training execution
    mlTrainForm.addEventListener('submit', trainMLModel);

    // Model inference execution
    mlPredictForm.addEventListener('submit', runMLPrediction);

    // Modal Control
    openPreviewBtn.addEventListener('click', openPreviewModal);
    closePreviewModal.addEventListener('click', () => previewModal.classList.add('hide'));
    previewModal.addEventListener('click', (e) => {
        if (e.target === previewModal) previewModal.classList.add('hide');
    });

    // Demo Datasets loaders
    loadSalesDemoBtn.addEventListener('click', () => loadDemoDataset('sales'));
    loadStudentDemoBtn.addEventListener('click', () => loadDemoDataset('student'));

    // Config marked markdown parser
    marked.setOptions({
        breaks: true,
        gfm: true
    });

    // Check if there is already an active session loaded by default on the server
    checkActiveSession();
});

/* ==========================================
   File Ingestion & Server Upload
   ========================================== */
function handleFileSelection(e) {
    if (e.target.files.length > 0) {
        uploadFile(e.target.files[0]);
    }
}

function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);
    if (state.sessionId) {
        formData.append('session_id', state.sessionId);
    }

    addMessage('bot', `🔄 Ingesting dataset **${file.name}**... Parsing schema structure and data distributions.`);
    
    fetchWithTimeout('/api/upload', {
        method: 'POST',
        body: formData
    }, 60000)
    .then(res => {
        if (!res.ok) {
            return res.json().then(err => { throw new Error(err.detail || 'Upload failed') }).catch(() => { throw new Error(`Server error (HTTP ${res.status})`); });
        }
        return res.json();
    })
    .then(data => {
        if (data.success) {
            state.sessionId = data.session_id;
            state.filename = data.filename;
            
            updateDatasetDisplay(data.summary, data.preview);
            addMessage('bot', `✅ **Dataset upload successful!**\n\nI have parsed **${data.summary.total_rows}** rows and **${data.summary.total_columns}** columns. You can now chat, generate charts, or run Machine Learning on this dataset!`);
            
            // Enable chat inputs
            chatInput.disabled = false;
            chatInput.placeholder = "Ask me to analyze, plot, clean, or train models...";
            chatSubmitBtn.disabled = false;
            quickPromptsRow.classList.remove('hide');
            
            // Re-bind quick prompts to the new columns
            setupQuickPromptListeners();
        }
    })
    .catch(err => {
        addMessage('bot', `❌ **Failed to load file:** ${err.message}`);
    });
}

function checkActiveSession() {
    fetchWithTimeout('/api/active-session', {}, 30000)
    .then(res => {
        if (!res.ok) throw new Error('Failed to check active session');
        return res.json();
    })
    .then(data => {
        if (data.active) {
            state.sessionId = data.session_id;
            state.filename = data.filename;
            
            updateDatasetDisplay(data.summary, data.preview);
            addMessage('bot', `✅ **Dataset preloaded successfully!**\n\nI have loaded **${data.filename}** containing **${data.summary.total_rows}** rows and **${data.summary.total_columns}** columns from the server. You can begin querying immediately!`);
            
            // Enable chat inputs
            chatInput.disabled = false;
            chatInput.placeholder = "Ask me to analyze, plot, clean, or train models...";
            chatSubmitBtn.disabled = false;
            quickPromptsRow.classList.remove('hide');
            
            // Re-bind quick prompts to the new columns
            setupQuickPromptListeners();
        }
    })
    .catch(err => {
        console.warn('No pre-existing session:', err.message);
    });
}

function updateDatasetDisplay(summary, preview) {
    state.dfSummary = summary;
    state.columns = summary.columns.map(c => c.column);
    
    // Header tag
    activeFilename.textContent = state.filename;
    activeFileIndicator.classList.remove('hide');
    resetDatasetBtn.classList.remove('hide');
    
    // Summary card
    statRows.textContent = summary.total_rows.toLocaleString();
    statCols.textContent = summary.total_columns.toLocaleString();
    statDups.textContent = summary.duplicates.toLocaleString();
    datasetStatsCard.classList.remove('hide');
    
    // Schema list
    schemaList.innerHTML = '';
    summary.columns.forEach(col => {
        const item = document.createElement('div');
        item.className = 'schema-item';
        
        const nullTag = col.missing > 0 ? `<span class="tag-pill null-alert">${col.missing_pct}% NaNs</span>` : '';
        const typeTag = col.general_type === 'Numeric' ? 
            `<span class="tag-pill numeric">Numeric</span>` : 
            `<span class="tag-pill categorical">Categorical</span>`;
            
        item.innerHTML = `
            <div class="col-meta">
                <span class="col-name" title="${col.column}">${col.column}</span>
                <span class="col-type">${col.type}</span>
            </div>
            <div class="col-tags">
                ${typeTag}
                ${nullTag}
            </div>
        `;
        schemaList.appendChild(item);
    });
    schemaContainer.classList.remove('hide');
    
    // Cache preview details for modal
    state.previewData = preview;
    
    // Setup ML forms dropdowns
    setupMLFormInputs(summary.columns);
}

/* ==========================================
   Interactive Chat Controllers
   ========================================== */
function handleChatSubmit(e) {
    e.preventDefault();
    const query = chatInput.value.trim();
    if (!query) return;
    
    chatInput.value = '';
    submitAgentQuery(query);
}

function submitAgentQuery(query) {
    addMessage('user', query);
    
    // Show typing animation
    typingIndicator.classList.remove('hide');
    chatFeed.scrollTop = chatFeed.scrollHeight;

    fetchWithTimeout('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            session_id: state.sessionId,
            query: query
        })
    }, 120000)
    .then(res => {
        if (!res.ok) {
            return res.json().then(err => { throw new Error(err.detail || 'Chat query failed') }).catch(parseErr => { 
                if (parseErr.message && parseErr.message !== 'Chat query failed') throw parseErr;
                throw new Error(`Server error (HTTP ${res.status}). The server may have encountered an internal error.`); 
            });
        }
        return res.json();
    })
    .then(data => {
        typingIndicator.classList.add('hide');
        
        // Formulate agent thoughts logs and markdown responses
        const thoughtsHtml = buildThoughtsLog(data.thoughts);
        const markdownHtml = marked.parse(data.markdown);
        
        const responseHtml = `
            ${thoughtsHtml}
            <div class="message-content">
                ${markdownHtml}
            </div>
        `;
        
        addMessage('bot', responseHtml, true);
        
        // If data cleaning took place, update displays
        if (data.updated_summary && data.updated_preview) {
            updateDatasetDisplay(data.updated_summary, data.updated_preview);
        }
        
        // If a chart represents part of the answer, render inside active viewport
        if (data.chart) {
            renderPlotlyChart(data.chart);
            // Flash the Visual Tab active
            switchDashboardTab('visual-tab');
        }

        // If an ML Train signal was intercepted, prime form and switch tabs
        if (data.ml_train) {
            primeMLForm(data.ml_train);
            switchDashboardTab('ml-tab');
        }
    })
    .catch(err => {
        typingIndicator.classList.add('hide');
        addMessage('bot', `⚠️ **Error processing query:** ${err.message}`);
    });
}

function addMessage(sender, content, isHTML = false) {
    const bubble = document.createElement('div');
    bubble.className = `chat-bubble ${sender}-bubble`;
    
    if (isHTML) {
        bubble.innerHTML = content;
    } else {
        bubble.innerHTML = `<div class="message-content">${marked.parse(content)}</div>`;
    }
    
    chatFeed.appendChild(bubble);
    chatFeed.scrollTop = chatFeed.scrollHeight;
}

function buildThoughtsLog(thoughts) {
    if (!thoughts || thoughts.length === 0) return '';
    
    const lines = thoughts.map(t => `<div class="thought-line">${escapeHTML(t)}</div>`).join('');
    
    return `
        <details class="agent-thoughts-summary" open>
            <summary><i class="fa-solid fa-terminal"></i> Multi-Agent Thought Transcripts</summary>
            <div class="thoughts-content">
                ${lines}
            </div>
        </details>
    `;
}

function escapeHTML(str) {
    return str.replace(/[&<>'"]/g, 
        tag => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[tag] || tag)
    );
}

function setupQuickPromptListeners() {
    const btns = quickPromptsRow.querySelectorAll('.quick-prompt-btn');
    // Simple click actions
    btns.forEach(btn => {
        // Clone to clear old events
        const newBtn = btn.cloneNode(true);
        btn.parentNode.replaceChild(newBtn, btn);
        
        newBtn.addEventListener('click', () => {
            const queryText = newBtn.textContent;
            submitAgentQuery(queryText);
        });
    });
}

/* ==========================================
   Dashboard Chart Renders (Plotly)
   ========================================== */
function renderPlotlyChart(chartConfig) {
    plotlyContainer.innerHTML = '';
    
    const themeLayout = {
        paper_bgcolor: 'rgba(0, 0, 0, 0)',
        plot_bgcolor: 'rgba(0, 0, 0, 0.1)',
        font: {
            family: 'Outfit, system-ui, sans-serif',
            color: 'hsl(210, 40%, 98%)'
        },
        xaxis: {
            gridcolor: 'rgba(255, 255, 255, 0.05)',
            linecolor: 'rgba(255, 255, 255, 0.1)',
            zerolinecolor: 'rgba(255, 255, 255, 0.1)'
        },
        yaxis: {
            gridcolor: 'rgba(255, 255, 255, 0.05)',
            linecolor: 'rgba(255, 255, 255, 0.1)',
            zerolinecolor: 'rgba(255, 255, 255, 0.1)'
        }
    };
    
    // Combine trace settings with dark-theme styling
    const mergedLayout = Object.assign({}, chartConfig.layout, themeLayout);
    if (chartConfig.layout.xaxis) Object.assign(mergedLayout.xaxis, chartConfig.layout.xaxis, themeLayout.xaxis);
    if (chartConfig.layout.yaxis) Object.assign(mergedLayout.yaxis, chartConfig.layout.yaxis, themeLayout.yaxis);
    
    Plotly.newPlot(plotlyContainer, chartConfig.data, mergedLayout, { responsive: true, displayModeBar: false });
    state.activeChart = true;
}

function switchDashboardTab(tabId) {
    tabButtons.forEach(b => {
        if (b.getAttribute('data-tab') === tabId) {
            b.classList.add('active');
        } else {
            b.classList.remove('active');
        }
    });
    
    tabContents.forEach(c => {
        if (c.id === tabId) {
            c.classList.add('active');
        } else {
            c.classList.remove('active');
        }
    });
}

/* ==========================================
   scikit-learn Live Machine Learning Models
   ========================================== */
function setupMLFormInputs(columns) {
    // Clear old options
    mlTargetSelect.innerHTML = '<option value="" disabled selected>Select a target column...</option>';
    mlFeaturesContainer.innerHTML = '';
    
    columns.forEach(col => {
        // Option 1: Populate Target Dropdown
        const opt = document.createElement('option');
        opt.value = col.column;
        opt.textContent = `${col.column} (${col.general_type})`;
        mlTargetSelect.appendChild(opt);
        
        // Option 2: Populate Features Checklist
        const label = document.createElement('label');
        label.className = 'checkbox-item';
        label.innerHTML = `
            <input type="checkbox" value="${col.column}" name="features" checked>
            <span>${col.column} <small style="color: var(--text-muted)">(${col.general_type})</small></span>
        `;
        mlFeaturesContainer.appendChild(label);
    });
    
    mlTrainBtn.disabled = false;
}

function primeMLForm(config) {
    mlTargetSelect.value = config.target;
    
    // Trigger exclusion
    const event = new Event('change');
    mlTargetSelect.dispatchEvent(event);
    
    // Check select features
    const checkboxes = mlFeaturesContainer.querySelectorAll('input[type="checkbox"]');
    checkboxes.forEach(cb => {
        if (config.features.includes(cb.value)) {
            cb.checked = true;
        } else {
            cb.checked = false;
        }
    });
    
    // Set Algorithm select
    if (config.model_type) {
        mlTypeSelect.value = config.model_type;
    }
}

function trainMLModel(e) {
    e.preventDefault();
    
    const target = mlTargetSelect.value;
    const selectedFeatures = [];
    mlFeaturesContainer.querySelectorAll('input[type="checkbox"]:checked').forEach(cb => {
        selectedFeatures.push(cb.value);
    });
    
    if (selectedFeatures.length === 0) {
        alert('Please select at least one feature column for training.');
        return;
    }
    
    mlTrainBtn.disabled = true;
    mlTrainBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Fitting Estimator Live...';
    
    fetchWithTimeout('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            session_id: state.sessionId,
            target_col: target,
            feature_cols: selectedFeatures,
            model_type: mlTypeSelect.value
        })
    }, 120000)
    .then(res => {
        if (!res.ok) {
            return res.json().then(err => { throw new Error(err.detail || 'Training failed') }).catch(parseErr => {
                if (parseErr.message && parseErr.message !== 'Training failed') throw parseErr;
                throw new Error(`Server error (HTTP ${res.status}). Model training encountered an internal error.`);
            });
        }
        return res.json();
    })
    .then(data => {
        mlTrainBtn.disabled = false;
        mlTrainBtn.innerHTML = '<i class="fa-solid fa-circle-play"></i> Train Model Live';
        
        if (data.success) {
            state.trainedModelInfo = data;
            
            // Build metrics
            renderModelMetrics(data);
            
            // Build Inference input forms dynamically
            renderInferenceForm(data.features_meta);
            
            addMessage('bot', `🤖 **Machine Learning Training Complete!**\nI trained a **${data.model_name}** to predict \`${data.target_column}\`.\n\n*Review the Predictive tab on the right to evaluate metrics and run real-time inference prediction!*`);
        }
    })
    .catch(err => {
        mlTrainBtn.disabled = false;
        mlTrainBtn.innerHTML = '<i class="fa-solid fa-circle-play"></i> Train Model Live';
        addMessage('bot', `❌ **Training failed:** ${err.message}`);
    });
}

function renderModelMetrics(modelData) {
    trainedModelBadge.textContent = modelData.model_name;
    trainedTargetBadge.textContent = `Target: ${modelData.target_column}`;
    
    metricsGrid.innerHTML = '';
    
    const metrics = modelData.metrics;
    for (const [key, val] of Object.entries(metrics)) {
        const card = document.createElement('div');
        card.className = 'metric-card';
        
        let scoreClass = '';
        let displayVal = val;
        
        if (key === 'r2' || key === 'accuracy' || key === 'f1') {
            displayVal = `${(val * 100).toFixed(2)}%`;
            if (val > 0.75) scoreClass = 'high-score';
        } else {
            displayVal = val.toFixed(4);
        }
        
        const cleanTitle = key.toUpperCase().replace('R2', 'R² Score (Variance)').replace('MSE', 'Mean Squared Error').replace('RMSE', 'Root MSE');
        
        card.innerHTML = `
            <div class="metric-title">${cleanTitle}</div>
            <div class="metric-number ${scoreClass}">${displayVal}</div>
        `;
        metricsGrid.appendChild(card);
    }
    
    mlMetricsSection.classList.remove('hide');
}

function renderInferenceForm(featuresMeta) {
    inferenceFieldsGrid.innerHTML = '';
    predictionOutputBox.classList.add('hide');
    
    featuresMeta.forEach(feat => {
        const group = document.createElement('div');
        group.className = 'form-group';
        
        let inputField = '';
        if (feat.type === 'numeric') {
            inputField = `
                <input type="number" 
                       name="${feat.name}" 
                       value="${feat.default}" 
                       step="any" 
                       min="${feat.min}" 
                       max="${feat.max}" 
                       class="form-control" 
                       required>
                <span class="form-sub-text">Bounds: [${feat.min.toFixed(2)} to ${feat.max.toFixed(2)}]</span>
            `;
        } else {
            const opts = feat.categories.map(c => `<option value="${c}">${c}</option>`).join('');
            inputField = `
                <select name="${feat.name}" class="form-control">
                    ${opts}
                </select>
            `;
        }
        
        group.innerHTML = `
            <label>${feat.name}</label>
            ${inputField}
        `;
        inferenceFieldsGrid.appendChild(group);
    });
    
    mlInferenceSection.classList.remove('hide');
}

function runMLPrediction(e) {
    e.preventDefault();
    
    const inputs = {};
    const formData = new FormData(mlPredictForm);
    for (const [key, value] of formData.entries()) {
        inputs[key] = value;
    }
    
    fetchWithTimeout('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            session_id: state.sessionId,
            inputs: inputs
        })
    }, 30000)
    .then(res => {
        if (!res.ok) {
            return res.json().then(err => { throw new Error(err.detail || 'Inference failed') }).catch(parseErr => {
                if (parseErr.message && parseErr.message !== 'Inference failed') throw parseErr;
                throw new Error(`Server error (HTTP ${res.status}).`);
            });
        }
        return res.json();
    })
    .then(data => {
        let prediction = data.prediction;
        if (typeof prediction === 'number') {
            prediction = prediction.toLocaleString(undefined, { maximumFractionDigits: 4 });
        }
        
        predictionOutputValue.textContent = prediction;
        
        // Show probabilities for classification if available
        if (data.probabilities) {
            predictionProbsBars.innerHTML = '';
            for (const [cls, prob] of Object.entries(data.probabilities)) {
                const pct = (prob * 100).toFixed(1);
                const row = document.createElement('div');
                row.className = 'prob-row';
                row.innerHTML = `
                    <div class="prob-meta">
                        <span>Class [${cls}]</span>
                        <span>${pct}%</span>
                    </div>
                    <div class="prob-bar-outer">
                        <div class="prob-bar-inner" style="width: ${pct}%"></div>
                    </div>
                `;
                predictionProbsBars.appendChild(row);
            }
            predictionProbsBox.classList.remove('hide');
        } else {
            predictionProbsBox.classList.add('hide');
        }
        
        predictionOutputBox.classList.remove('hide');
    })
    .catch(err => {
        alert(`Prediction failed: ${err.message}`);
    });
}

/* ==========================================
   Dataset Reset Function
   ========================================== */
function resetDataset() {
    if (!state.sessionId) return;
    
    if (!confirm('Are you sure you want to revert the active dataset to its original uploaded state? This resets all data cleaning operations.')) {
        return;
    }
    
    fetchWithTimeout('/api/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: state.sessionId })
    }, 30000)
    .then(res => res.json())
    .then(data => {
        if (data.success) {
            updateDatasetDisplay(data.summary, data.preview);
            addMessage('bot', '🔄 **Dataset reset to original structure.** All working matrices have been reverted.');
        }
    })
    .catch(err => {
        alert('Reset failed: ' + err.message);
    });
}

/* ==========================================
   Tabular Overlay Preview Modal
   ========================================== */
function openPreviewModal() {
    if (!state.previewData) return;
    
    const columns = state.previewData.columns;
    const records = state.previewData.data;
    
    // Header
    previewTheadTr.innerHTML = '<th>#</th>';
    columns.forEach(col => {
        const th = document.createElement('th');
        th.textContent = col;
        previewTheadTr.appendChild(th);
    });
    
    // Rows
    previewTbody.innerHTML = '';
    records.forEach((row, idx) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `<td><strong>${idx + 1}</strong></td>`;
        
        columns.forEach(col => {
            const td = document.createElement('td');
            const val = row[col];
            td.textContent = val !== null ? val : 'NaN';
            tr.appendChild(td);
        });
        
        previewTbody.appendChild(tr);
    });
    
    previewModal.classList.remove('hide');
}

/* ==========================================
   In-Memory Demo Dataset Generators (CSVs)
   ========================================== */
function loadDemoDataset(type) {
    let csvContent = '';
    let filename = '';
    
    if (type === 'sales') {
        filename = 'electronics_sales_demo.csv';
        // Headers
        csvContent = 'Date,Category,Product,Units_Sold,Unit_Price,Region,Rating\n';
        
        const categories = ['Electronics', 'Home Office', 'Mobile Accessories', 'Audio Gear'];
        const products = {
            'Electronics': ['4K Monitor', 'Mechanical Keyboard', 'Docking Station', 'Dual-Band Router'],
            'Home Office': ['Ergonomic Chair', 'LED Desk Lamp', 'Cable Organizer', 'Standing Desk'],
            'Mobile Accessories': ['Power Bank 20k', 'Wireless Charger', 'Phone Tripod', 'USB-C Cable Pack'],
            'Audio Gear': ['Noise Cancelling Headphones', 'Bluetooth Speaker', 'Studio Microphone', 'True Wireless Earbuds']
        };
        const prices = {
            '4K Monitor': 329.99, 'Mechanical Keyboard': 89.99, 'Docking Station': 129.99, 'Dual-Band Router': 79.99,
            'Ergonomic Chair': 249.99, 'LED Desk Lamp': 39.99, 'Cable Organizer': 19.99, 'Standing Desk': 449.99,
            'Power Bank 20k': 45.00, 'Wireless Charger': 29.99, 'Phone Tripod': 24.99, 'USB-C Cable Pack': 14.99,
            'Noise Cancelling Headphones': 199.99, 'Bluetooth Speaker': 59.99, 'Studio Microphone': 89.99, 'True Wireless Earbuds': 69.99
        };
        const regions = ['North America', 'Europe', 'Asia-Pacific', 'Latin America'];
        
        // Generate ~150 realistic rows
        const start_date = new Date(2025, 0, 1);
        for (let i = 0; i < 150; i++) {
            const dateStr = new Date(start_date.getTime() + i * 24 * 60 * 60 * 1000).toISOString().split('T')[0];
            const cat = categories[Math.floor(Math.random() * categories.length)];
            const prodList = products[cat];
            const prod = prodList[Math.floor(Math.random() * prodList.length)];
            const price = prices[prod];
            
            // Units sold inversely correlated to price + random noise
            let baseUnits = Math.round(150 / (price ** 0.35));
            const units = Math.max(1, baseUnits + Math.floor(Math.random() * 5) - 2);
            
            const region = regions[Math.floor(Math.random() * regions.length)];
            const rating = (3.5 + Math.random() * 1.5).toFixed(1);
            
            csvContent += `${dateStr},${cat},${prod},${units},${price},${region},${rating}\n`;
        }
    } else {
        filename = 'student_performance_demo.csv';
        // Headers
        csvContent = 'StudentID,Attendance_Pct,Study_Hours_Per_Week,Prev_Grade,Extra_Curricular,Final_Exam_Score\n';
        
        // Generate ~140 rows representing student score attributes
        for (let i = 1; i <= 140; i++) {
            const studentId = 1000 + i;
            
            // Predictor variables
            const attendance = Math.round(60 + Math.random() * 40); // 60% to 100%
            const hours = Math.round(2 + Math.random() * 18); // 2 to 20 hours per week
            const prevGrade = Math.round(50 + Math.random() * 45); // 50 to 95 score
            const extra = Math.random() > 0.4 ? 'Yes' : 'No';
            
            // Compute Target Final Exam Score representing realistic feature coefficients + random noise
            const extraBoost = extra === 'Yes' ? 3.5 : 0.0;
            let finalScore = (0.25 * attendance) + (1.2 * hours) + (0.45 * prevGrade) + extraBoost + (Math.random() * 8 - 4);
            
            // Bound final score to 100 max, 25 min
            finalScore = Math.max(25, Math.min(100, Math.round(finalScore)));
            
            csvContent += `${studentId},${attendance},${hours},${prevGrade},${extra},${finalScore}\n`;
        }
    }
    
    // Create Blob and Upload File dynamically!
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const file = new File([blob], filename, { type: 'text/csv' });
    
    uploadFile(file);
}
