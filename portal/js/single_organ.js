/* single_organ.js — BioTwin | Individual Organ Anatomical Engine */
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';

let canvas, renderer, scene, camera, controls;
const W = () => canvas.parentElement.clientWidth;
const H = () => canvas.parentElement.clientHeight;

function initEngine() {
    canvas = document.getElementById('organ-canvas');
    if (!canvas) return;

    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(W(), H());
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.0;

    scene = new THREE.Scene();
    scene.background = null; 

    camera = new THREE.PerspectiveCamera(45, W() / H(), 0.1, 1000);
    camera.position.set(0, 0, 5);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.autoRotate = true;
    controls.autoRotateSpeed = 0.5;

    // Lighting
    scene.add(new THREE.AmbientLight(0xffffff, 1.5));
    const dirLight = new THREE.DirectionalLight(0xffffff, 2.0);
    dirLight.position.set(5, 10, 7);
    scene.add(dirLight);

    const pointLight = new THREE.PointLight(0xffffff, 2.0);
    pointLight.position.set(-5, 5, -5);
    scene.add(pointLight);
}

// --- Simulation State ---
let model = null;
let trajectory = [];
const organType = document.body.dataset.organ; 

const ORGAN_MODELS = {
    heart: 'models/realistic_human_heart.glb',
    liver: 'models/liver.glb',
    kidney: 'models/kidney.glb'
};

// --- Core Functions ---
function calculateHomeostasis(data) {
    if (!data) return 0.95;
    
    // Calculate individual organ scores
    const altVal = parseFloat(data.alt || 35);
    const crVal = parseFloat(data.creatinine || 1.1);
    const tropVal = parseFloat(data.troponin || 0.01);
    
    const liverScore = Math.max(0, 1 - (altVal / 200));
    const kidneyScore = Math.max(0, 1 - (crVal / 4.0));
    const heartScore = Math.max(0, 1 - (tropVal / 0.4)); // Troponin sensitivity

    // Return the score for the CURRENT organ page
    if (organType === 'heart') return heartScore;
    if (organType === 'liver') return liverScore;
    if (organType === 'kidney') return kidneyScore;

    // Default to average if organ type is unknown
    return (liverScore + kidneyScore + heartScore) / 3;
}

window.updateVisuals = function(score, data) {
    if (!model) return;

    // --- Physiological Color Interpolation (Smooth Transitions) ---
    const criticalColor = new THREE.Color(0xef4444); // Red
    const warningColor = new THREE.Color(0xf97316);  // Orange
    const improvingColor = new THREE.Color(0xeab308); // Yellow
    const healthyColor = new THREE.Color(0x000000);  // Natural Texture (No Glow)
    
    let targetColor = new THREE.Color();
    let targetIntensity = 0;

    if (score < 0.3) {
        const t = score / 0.3;
        targetColor.copy(criticalColor).lerp(warningColor, t);
        targetIntensity = 3.0 - (t * 1.0); 
    } else if (score < 0.6) {
        const t = (score - 0.3) / 0.3;
        targetColor.copy(warningColor).lerp(improvingColor, t);
        targetIntensity = 2.0 - (t * 0.8); 
    } else if (score < 0.9) {
        const t = (score - 0.6) / 0.3;
        targetColor.copy(improvingColor).lerp(healthyColor, t);
        targetIntensity = 1.2 * (1 - t); 
    } else {
        targetColor.setHex(0x000000);
        targetIntensity = 0;
    }

    model.traverse((child) => {
        if (child.isMesh && child.material && child.material.emissive) {
            child.material.emissive.copy(targetColor);
            child.material.emissiveIntensity = targetIntensity;
            child.visible = true;
            if (child.material.opacity < 1) child.material.opacity = 1.0;
        }
    });

    window.currentModelIntensity = targetIntensity; // Save for animation pulse

    const valEl = document.getElementById('current-val');
    const statusEl = document.getElementById('current-status');
    if (valEl) valEl.innerText = Math.round(score * 100) + '%';
    if (statusEl) {
        statusEl.innerText = score >= 0.9 ? 'Healthy' : (score >= 0.6 ? 'Recovering' : (score >= 0.3 ? 'Warning' : 'Critical'));
        statusEl.className = 'status-badge ' + (score >= 0.9 ? 's-stable' : (score >= 0.6 ? 's-improving' : (score >= 0.3 ? 's-moderate' : 's-high')));
    }
}

async function loadOrgan() {
    const dracoLoader = new DRACOLoader();
    dracoLoader.setDecoderPath('https://cdn.jsdelivr.net/npm/three@0.165.0/examples/jsm/libs/draco/');
    const loader = new GLTFLoader();
    loader.setDRACOLoader(dracoLoader);

    loader.load(ORGAN_MODELS[organType], (gltf) => {
        model = gltf.scene;
        
        // Initial state update
        const bm = BioTwinStorage.getBiomarkers();
        const patient = BioTwinStorage.getActivePatient();
        
        // Set Patient Header
        if (patient && document.getElementById('patient-name-header')) {
            document.getElementById('patient-name-header').innerText = `${patient.name}'s ${organType.charAt(0).toUpperCase() + organType.slice(1)} Twin`;
        }

        if (bm) {
            window.initialBiomarkers = JSON.parse(JSON.stringify(bm));
            
            // Populate Current Values in UI
            if (organType === 'heart') {
                if(document.getElementById('val-troponin')) document.getElementById('val-troponin').innerText = bm.troponin || '0.012';
                if(document.getElementById('init-troponin')) document.getElementById('init-troponin').innerText = bm.troponin || '0.012';
                if(document.getElementById('init-cdi')) document.getElementById('init-cdi').innerText = '0.9';
            } else if (organType === 'liver') {
                if(document.getElementById('val-alt')) document.getElementById('val-alt').innerText = bm.alt || '35';
                if(document.getElementById('val-ast')) document.getElementById('val-ast').innerText = bm.ast || '30';
                if(document.getElementById('init-alt')) document.getElementById('init-alt').innerText = bm.alt || '35';
                if(document.getElementById('init-ast')) document.getElementById('init-ast').innerText = bm.ast || '30';
                if(document.getElementById('init-bilirubin')) document.getElementById('init-bilirubin').innerText = bm.bilirubin || '1.0';
            } else if (organType === 'kidney') {
                if(document.getElementById('val-creatinine')) document.getElementById('val-creatinine').innerText = bm.creatinine || '1.1';
                if(document.getElementById('val-egfr')) document.getElementById('val-egfr').innerText = Math.round(bm.egfr || 90);
                if(document.getElementById('init-creatinine')) document.getElementById('init-creatinine').innerText = bm.creatinine || '1.1';
                if(document.getElementById('init-egfr')) document.getElementById('init-egfr').innerText = Math.round(bm.egfr || 90);
            }

            updateVisuals(calculateHomeostasis(bm), bm);
        }

        // Center and Scale
        const box = new THREE.Box3().setFromObject(model);
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z);
        const scale = 3.5 / maxDim;
        model.position.sub(center.multiplyScalar(scale));
        model.scale.setScalar(scale);
        scene.add(model);
    }, undefined, (err) => {
        console.error("GLB Load Error:", err);
    });
}

async function loadDrugs() {
    const select = document.getElementById('drug-select');
    if (!select) return;

    const treatments = {
        liver: [
            { id: 'silymarin', name: 'Silymarin (Hepatic Recovery)' },
            { id: 'metformin', name: 'Metformin (Metabolic Support)' }
        ],
        heart: [
            { id: 'ramipril', name: 'Ramipril (Cardiac Protection)' },
            { id: 'lisinopril', name: 'Lisinopril (ACE Inhibitor)' },
            { id: 'furosemide', name: 'Furosemide (Diuretic)' }
        ],
        kidney: [
            { id: 'lisinopril', name: 'Lisinopril (Renal Protection)' },
            { id: 'ramipril', name: 'Ramipril (ACE Inhibitor)' }
        ]
    };

    const organTreatments = treatments[organType] || [];
    let html = '<option value="none">Choose Curative Medication...</option>';
    html += '<optgroup label="✨ Curative / Healing">';
    organTreatments.forEach(t => {
        html += `<option value="${t.id}">${t.name}</option>`;
    });
    html += '</optgroup>';
    select.innerHTML = html;
}

window.changeDay = function(delta) {
    const slider = document.getElementById('timeline-slider');
    if (!slider) return;
    let newVal = parseInt(slider.value) + delta;
    if (newVal < 0) newVal = 0;
    if (newVal > 30) newVal = 30;
    slider.value = newVal;
    updateTimeline(newVal);
};

window.simulateDrug = async function() {
    const drug = document.getElementById('drug-select').value;
    if (drug === 'none') {
        alert("Please select a drug for simulation.");
        return;
    }
    
    const log = document.getElementById('sim-log');
    log.innerHTML = `<p class="sim-step">💉 Administering ${drug.toUpperCase()}...</p>`;
    log.innerHTML += `<p class="sim-step">🧬 Synchronizing BioTwin state with server...</p>`;
    
    const biomarkers = BioTwinStorage.getBiomarkers();
    if (!biomarkers) {
        log.innerHTML += `<p class="sim-step error">❌ No patient data found. Please select a patient on the dashboard first.</p>`;
        return;
    }
    
    window.initialBiomarkers = JSON.parse(JSON.stringify(biomarkers));
    
    try {
        const res = await fetch('http://127.0.0.1:8000/api/v1/trajectory-forecast', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                patient: biomarkers,
                drug_name: drug
            })
        });
        
        const data = await res.json();
        if (data.success) {
            trajectory = data.trajectory;
            log.innerHTML += `<p class="sim-step success">✅ Simulation complete. Timeline active.</p>`;
            
            const sliderCont = document.getElementById('timeline-container');
            if (sliderCont) sliderCont.style.display = 'block';
            
            updateTimeline(0);
        } else {
            log.innerHTML += `<p class="sim-step error">❌ Simulation failed: ${data.detail || 'Unknown error'}</p>`;
        }
    } catch (err) {
        log.innerHTML += `<p class="sim-step error">❌ Server error: ${err.message}</p>`;
    }
};

window.updateTimeline = function(day) {
    const d = Math.max(0, Math.min(30, parseInt(day) || 0));
    
    const slider = document.getElementById('timeline-slider');
    const manualInput = document.getElementById('manual-day-input');
    if (slider) slider.value = d;
    if (manualInput) manualInput.value = d;
    
    const idx = Math.min(trajectory.length - 1, Math.floor(d * (trajectory.length - 1) / 30));
    const data = trajectory[idx];
    if (!data) return;
    
    document.getElementById('timeline-label').innerText = d === 0 ? "Admission" : `Day ${d}`;
    
    const score = calculateHomeostasis(data);
    updateVisuals(score, data);
    
    updateComparison('heart', 'val-troponin', data.troponin, window.initialBiomarkers?.troponin, 3, true);
    updateComparison('heart', 'val-cdi', score, 0.9, 3, false); 
    updateComparison('liver', 'val-alt', data.alt, window.initialBiomarkers?.alt, 1, true);
    updateComparison('liver', 'val-ast', data.ast, window.initialBiomarkers?.ast, 1, true);
    updateComparison('liver', 'val-bilirubin', data.bilirubin || (data.alt / 40), window.initialBiomarkers?.bilirubin, 1, true);
    updateComparison('kidney', 'val-creatinine', data.creatinine, window.initialBiomarkers?.creatinine, 2, true);
    updateComparison('kidney', 'val-egfr', data.egfr, window.initialBiomarkers?.egfr, 0, false);

    updateXAI(document.getElementById('drug-select').value, data, d);
};

window.updateXAI = function(drug, data, day) {
    const xai = document.getElementById('xai-explanation');
    if (!xai) return;

    let text = `<strong style="display:block; margin-bottom:10px; color:#3b82f6; font-size:1.1rem;">🌟 Your Recovery Journey - Day ${day}</strong>`;
    
    if (day === 0) {
        text += `<p>This is your starting point. Right now, your ${organType} is working harder than it should to keep you healthy. We've detected some stress in your system, but the good news is we've started the right treatment.</p>`;
    } else {
        const drugName = drug.charAt(0).toUpperCase() + drug.slice(1);
        const currentScore = calculateHomeostasis(data);
        const initialScore = calculateHomeostasis(trajectory[0]);
        const progress = Math.round((currentScore - initialScore) * 100);
        
        // Simple Analogy mapping
        const analogies = {
            liver: "Your liver is like your body's personal filter. Right now, the filter is getting cleaner and more efficient.",
            heart: "Your heart is the engine of your body. We're seeing the strain on the engine decrease as it finds its rhythm.",
            kidney: "Your kidneys act as the body's waste disposal. They are now clearing out toxins much more effectively."
        };

        const drugSimplified = {
            silymarin: "a natural shield for your liver cells",
            metformin: "a balance-restorer for your metabolism",
            ramipril: "a gentle relaxer for your heart and blood vessels",
            lisinopril: "a protective shield for your internal filters",
            furosemide: "a way to help your body flush out extra pressure"
        };

        const simpleDrug = drugSimplified[drug] || "your prescribed medication";
        const organStory = analogies[organType] || "Your body is working to find its balance.";

        text += `<p>${organStory}</p>`;
        
        // --- Phase-Based Storytelling ---
        if (currentScore >= 0.95) {
            text += `<p style="color:#059669; font-weight:700; font-size:1.1rem;">🏆 Goal Achieved: Peak Vitality!</p>`;
            text += `<p>Your ${organType} has reached its maximum potential health. The biological twin confirms that you have fully recovered from the initial injury. Your body's internal filters and engines are now running at 100% efficiency.</p>`;
        } else if (day >= 1 && day <= 7) {
            // PHASE 1: STABILIZATION
            text += `<p style="color:#3b82f6; font-weight:600;">Phase 1: Stabilization & Shock Response</p>`;
            text += `<p>In these first few days, the ${simpleDrug} is focusing on stopping any further damage. It's like putting out a fire before rebuilding the house. Your body is currently absorbing the medicine and stabilizing your vital levels.</p>`;
        } else if (day >= 8 && day <= 20) {
            // PHASE 2: ACTIVE HEALING
            text += `<p style="color:#8b5cf6; font-weight:600;">Phase 2: Deep Cellular Healing</p>`;
            text += `<p>Now that you are stable, the real repair work has begun. The medicine is helping your cells regenerate and reducing the internal inflammation. You are currently in the most important part of your recovery journey.</p>`;
        } else if (day >= 21 && day <= 30) {
            // PHASE 3: OPTIMIZATION
            text += `<p style="color:#10b981; font-weight:600;">Phase 3: Strengthening & Optimization</p>`;
            text += `<p>Your body is now focusing on getting back to its strongest self. We are seeing your ${organType} regain its full capacity. The focus now is on long-term health and making sure this problem doesn't come back.</p>`;
        }

        // Show improvement specific to the day
        if (progress > 0) {
            text += `<p style="margin-top:10px; font-size:0.85rem; background:#f0fdf4; padding:8px; border-radius:8px; color:#16a34a; border-left:4px solid #22c55e;">✨ Progress Update: You are currently <strong>${progress}% better</strong> than when you started.</p>`;
        }
    }
    
    xai.innerHTML = `<div style="line-height:1.6; color:#475569; animation: fadeIn 0.5s ease-out;">${text}</div>`;
};

function updateComparison(type, id, val, init, decimals, lowerIsBetter) {
    if (organType !== type) return;
    const el = document.getElementById(id);
    if (!el) return;
    
    if (typeof val !== 'number') {
        el.innerText = "--";
        return;
    }
    
    el.innerText = val.toFixed(decimals);
    
    if (init === undefined || init === null) return;
    const diff = val - init;
    if (Math.abs(diff) < 0.0001) return;

    const better = lowerIsBetter ? (val < init) : (val > init);
    const existing = el.parentElement.querySelector('.comparison-badge');
    if (existing) existing.remove();
    
    const badge = document.createElement('span');
    badge.className = `comparison-badge ${better ? 'comp-better' : 'comp-worse'}`;
    badge.style.display = 'inline-flex';
    badge.style.alignItems = 'center';
    badge.style.gap = '2px';
    badge.innerHTML = `<ion-icon name="${better ? 'trending-down' : 'trending-up'}"></ion-icon> ${better ? 'Recovering' : 'Stressing'}`;
    el.parentElement.appendChild(badge);
}

function animate() {
    if (!renderer || !controls) return;
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
}

window.addEventListener('resize', () => {
    camera.aspect = W() / H();
    camera.updateProjectionMatrix();
    renderer.setSize(W(), H());
});

initEngine();
loadOrgan();
loadDrugs();
animate();
