/**
 * BioTwin API Integration Layer
 * Centralized service for backend communication.
 * 
 * All pages must use these methods — never call fetch() directly.
 * Storage key: 'bt_biomarkers' is the single source of truth.
 */

const API_BASE_URL = 'http://127.0.0.1:8000/api/v1';

const BioTwinAPI = {

    // 1. Extract biomarkers from medical report (Upload Report Page)
    async extractBiomarkers(file) {
        const formData = new FormData();
        formData.append('file', file);
        const response = await fetch(`${API_BASE_URL}/extract`, {
            method: 'POST',
            body: formData
        });
        if (!response.ok) throw new Error(`Extract failed: ${response.status}`);
        return await response.json();
    },

    // 2. Calculate baseline clinical metrics (After Extraction)
    async calculateMetrics(biomarkers) {
        const response = await fetch(`${API_BASE_URL}/calculate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(biomarkers)
        });
        if (!response.ok) throw new Error(`Calculate failed: ${response.status}`);
        return await response.json();
    },

    // 3. Predict disease risks (Predictions Page)
    async predictRisks(biomarkers) {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(biomarkers)
        });
        if (!response.ok) throw new Error(`Predict failed: ${response.status}`);
        return await response.json();
    },

    // 4. Run What-If simulation (changes creatinine/troponin by delta)
    async runWhatIf(patient, mutations) {
        const response = await fetch(`${API_BASE_URL}/what-if`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ patient, mutations })
        });
        if (!response.ok) throw new Error(`What-If failed: ${response.status}`);
        return await response.json();
    },

    // 5. Run drug simulation using SIDER toxicity data
    // patient must have: { creatinine, alt, troponin, egfr }
    async simulateDrug(patient, drugName) {
        const response = await fetch(`${API_BASE_URL}/simulate`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ patient, drug_name: drugName || 'none' })
        });
        if (!response.ok) throw new Error(`Simulate failed: ${response.status}`);
        return await response.json();
    },

    // 6. Forecast 24-week trajectory (Simulation/Trajectory Page)
    async getTrajectory(patient, drugName = 'none') {
        const response = await fetch(`${API_BASE_URL}/trajectory-forecast`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ patient, drug_name: drugName })
        });
        if (!response.ok) throw new Error(`Trajectory failed: ${response.status}`);
        return await response.json();
    },

    // 7. LSTM Biomarker Forecast (next 10 steps)
    async forecastLSTM(biomarkers) {
        const response = await fetch('http://127.0.0.1:8000/api/v1/forecast-lstm', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(biomarkers)
        });
        if (!response.ok) throw new Error(`LSTM Forecast failed: ${response.status}`);
        return await response.json();
    },

    // 8. Search drug by name (SIDER database)
    async getDrugProfile(drugName) {
        const response = await fetch(`${API_BASE_URL}/drugs?q=${encodeURIComponent(drugName)}`);
        if (!response.ok) throw new Error(`Drug lookup failed: ${response.status}`);
        return await response.json();
    },

    // 9. Get list of available drugs
    async getDrugs() {
        const response = await fetch(`${API_BASE_URL}/drugs`);
        if (!response.ok) throw new Error(`Drug list failed: ${response.status}`);
        const data = await response.json();
        return data.drugs || [];
    },

    // 10. Benchmarking against matched cohorts (Cohort Page)
    async getCohortBenchmark(biomarkers, organ = 'kidney') {
        // cohort_engine expects current_stress_score — derive from organ health
        const stressScore = BioTwinStorage.getDamageScore(organ);
        const profile = {
            ...biomarkers,
            current_stress_score: stressScore,
            comorbidity_score: 0
        };
        const response = await fetch(`${API_BASE_URL}/cohort-benchmark`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ profile, organ_name: organ })
        });
        if (!response.ok) throw new Error(`Benchmark failed: ${response.status}`);
        return await response.json();
    },

    // 11. Save patient assessment to audit trail
    async savePatient(patient, results) {
        const response = await fetch(`${API_BASE_URL}/patient/save`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ patient, results })
        });
        if (!response.ok) throw new Error(`Save failed: ${response.status}`);
        return await response.json();
    },

    // 12. Health check
    async checkHealth() {
        try {
            const response = await fetch(`${API_BASE_URL}/health`);
            return await response.json();
        } catch (e) {
            return { status: 'offline' };
        }
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Data Persistence — single storage key 'bt_biomarkers'
// All pages MUST use these helpers. Do NOT access localStorage directly.
// ─────────────────────────────────────────────────────────────────────────────
const BioTwinStorage = {
    // Biomarkers (extracted from report or entered manually)
    saveBiomarkers: (data) => {
        localStorage.setItem('bt_biomarkers', JSON.stringify(data));
        // Also keep legacy key for backwards compatibility
        localStorage.setItem('extracted_biomarkers', JSON.stringify(data));
    },
    getBiomarkers: () => {
        // Check both keys for compatibility
        const data = localStorage.getItem('bt_biomarkers') || localStorage.getItem('extracted_biomarkers');
        if (!data) return null;
        let parsed = JSON.parse(data);

        // 👻 Ghost Mode Logic
        const settings = JSON.parse(localStorage.getItem('biotwin_settings') || '{}');
        if (settings.ghost === true && parsed.patient_name) {
            parsed.patient_name = 'Anonymous Patient (Ghost Mode)';
            parsed.patient_id = 'P-XXXX';
        }
        return parsed;
    },

    // Prediction results (from /api/v1/predict)
    savePredictions: (data) => localStorage.setItem('bt_predictions', JSON.stringify(data)),
    getPredictions: () => {
        const data = localStorage.getItem('bt_predictions');
        return data ? JSON.parse(data) : null;
    },

    // Simulation results (from /api/v1/simulate or /api/v1/trajectory-forecast)
    saveSimulation: (data) => localStorage.setItem('bt_simulation', JSON.stringify(data)),
    getSimulation: () => {
        const data = localStorage.getItem('bt_simulation');
        return data ? JSON.parse(data) : null;
    },

    // Patient info (name, id, etc.)
    savePatientInfo: (info) => localStorage.setItem('bt_patient_info', JSON.stringify(info)),
    getPatientInfo: () => {
        const data = localStorage.getItem('bt_patient_info');
        if (!data) return null;
        let parsed = JSON.parse(data);

        // 👻 Ghost Mode Logic
        const settings = JSON.parse(localStorage.getItem('biotwin_settings') || '{}');
        if (settings.ghost === true) {
            parsed.name = 'Anonymous Patient (Ghost Mode)';
            parsed.id = 'P-XXXX';
        }
        return parsed;
    },
    // Alias for organ views
    getActivePatient: () => BioTwinStorage.getPatientInfo(),

    // 🔄 Context Switching Logic
    activatePatient: (patientId) => {
        const patients = JSON.parse(localStorage.getItem('biotwin_patients') || '[]');
        const patient = patients.find(p => p.id === patientId);
        if (patient && patient.data) {
            // Set as active session biomarkers
            BioTwinStorage.saveBiomarkers(patient.data);
            BioTwinStorage.savePatientInfo({ name: patient.name, id: patient.id });
            
            // Clear old predictions/simulations so they re-calculate for the new patient
            localStorage.removeItem('bt_predictions');
            localStorage.removeItem('bt_simulation');
            localStorage.removeItem('bt_metrics');
            return true;
        }
        return false;
    },

    // Helper: get organ damage score from cached predictions
    getDamageScore: (organ) => {
        const predictions = localStorage.getItem('bt_predictions');
        if (!predictions) return 0.3;
        try {
            const p = JSON.parse(predictions);
            const key = organ === 'kidney' ? 'aki' : (organ === 'heart' ? 'cardiac' : 'liver');
            return p[key]?.probability || 0.3;
        } catch (e) { return 0.3; }
    },

    // Clear all stored data (logout/new patient)
    clear: () => {
        ['bt_biomarkers', 'extracted_biomarkers', 'bt_predictions',
         'bt_simulation', 'bt_patient_info', 'bt_metrics'].forEach(k => localStorage.removeItem(k));
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Clinical Utility Helpers
// ─────────────────────────────────────────────────────────────────────────────
const BioTwinUtils = {
    // Get risk label and CSS color class from probability
    getRiskLabel: (prob) => {
        if (prob > 0.6)  return { label: 'High',     cls: 'status-high',     color: '#ef4444' };
        if (prob > 0.3)  return { label: 'Moderate', cls: 'status-moderate', color: '#f59e0b' };
        return            { label: 'Low',       cls: 'status-low',      color: '#10b981' };
    },

    // Format a probability as a percentage string
    pct: (prob) => `${Math.round(prob * 100)}%`,

    // Check if biomarkers are loaded; redirect to upload if not
    requireBiomarkers: (redirectUrl = 'upload_report.html') => {
        const data = BioTwinStorage.getBiomarkers();
        if (!data || Object.keys(data).length === 0) {
            window.location.href = redirectUrl;
            return null;
        }
        return data;
    },

    // Global Logout Handler
    logout: () => {
        BioTwinStorage.clear();
        localStorage.removeItem('biotwin_logged_in'); // Clear session flag
        window.location.href = 'login.html';
    }
};

// Global logout shortcut
window.logout = BioTwinUtils.logout;
