/* twin3d.js — BioTwin | High-Fidelity HDR Anatomy Engine */
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';

const canvas = document.getElementById('twin-canvas');
const W = () => canvas.parentElement.clientWidth;
const H = () => canvas.parentElement.clientHeight;

// ── Renderer (Cinematic Setup) ───────────────────────────────────────────
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(W(), H());

// ✅ CRITICAL PBR CONFIG
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0; 
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x060d1a);

const camera = new THREE.PerspectiveCamera(45, W() / H(), 0.01, 1000);
camera.position.set(0, 1.5, 4);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.05;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.6;

// ── Lighting & HDR Settings ──────────────────────────────────────────
const settings = JSON.parse(localStorage.getItem('biotwin_settings') || '{}');
const hdrEnabled = settings.hdr !== false;

const ambient = new THREE.AmbientLight(0xffffff, 0.4);
scene.add(ambient);

const dirLight = new THREE.DirectionalLight(0xffffff, 1.0);
dirLight.position.set(5, 10, 7);
dirLight.castShadow = true;
scene.add(dirLight);

if (hdrEnabled) {
    new RGBELoader().load('https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr', (texture) => {
        texture.mapping = THREE.EquirectangularReflectionMapping;
        scene.environment = texture;
    });
} else {
    const fillLight = new THREE.DirectionalLight(0xffffff, 0.5);
    fillLight.position.set(-5, 5, -5);
    scene.add(fillLight);
    renderer.toneMapping = THREE.NoToneMapping; 
}

// ── Risk Helpers ──────────────────────────────────────────────────────────
const riskHex = p => p > 0.6 ? 0xef4444 : p > 0.3 ? 0xf59e0b : 0x10b981;
const riskColor = p => p > 0.6 ? '#ef4444' : p > 0.3 ? '#f59e0b' : '#10b981';
const riskLabel = p => p > 0.6 ? 'High' : p > 0.3 ? 'Moderate' : 'Stable';
const riskCls = p => p > 0.6 ? 's-high' : p > 0.3 ? 's-moderate' : 's-stable';

// ── Material → Clinical Mapping & Natural Colors ──────────────────────────
const ANATOMY_CONFIG = {
    'Bone':          { key: 'structural',  color: 0xeae2d1, opacity: 1.0,  metal: 0.1, rough: 0.7 }, // Creamy Bone
    'Cartilage':     { key: 'structural',  color: 0xc4e0e5, opacity: 0.7,  metal: 0.0, rough: 0.4 }, // Bluish Joints
    'Cartilage.001': { key: 'structural',  color: 0xc4e0e5, opacity: 0.7,  metal: 0.0, rough: 0.4 },
    'Lung.001':      { key: 'respiratory', color: 0xff9a9a, opacity: 1.0,  metal: 0.0, rough: 0.9 }, // Pinkish Lungs
    'Bronchi.001':   { key: 'respiratory', color: 0xe2e8f0, opacity: 1.0,  metal: 0.0, rough: 0.5 },
    'Organ.001':     { key: 'organ',       color: 0x8b2b22, opacity: 1.0,  metal: 0.1, rough: 0.5 }, // Deep Liver Red/Brown
    'Intestine.001': { key: 'digestive',   color: 0xef9a85, opacity: 1.0,  metal: 0.0, rough: 0.6 }, // Intestinal Pink
    'Mucosa.001':    { key: 'digestive',   color: 0xffd1ba, opacity: 0.5,  metal: 0.0, rough: 0.2 },
    'Peritoneum.001':{ key: 'digestive',   color: 0xffffff, opacity: 0.1,  metal: 0.2, rough: 0.1 },
    'Ductus.001':    { key: 'digestive',   color: 0x3fb16b, opacity: 1.0,  metal: 0.0, rough: 0.5 }, // Gallbladder/Bile Green
    'Gland.001':     { key: 'gland',       color: 0xeae047, opacity: 1.0,  metal: 0.0, rough: 0.5 }, // Endocrine Yellow
    'Muscles.001':   { key: 'cardiac',     color: 0xa51d2d, opacity: 1.0,  metal: 0.0, rough: 0.8 }, // Deep Muscle Red
    'Ligament.001':  { key: 'structural',  color: 0xf1f5f9, opacity: 0.8,  metal: 0.0, rough: 0.3 },
    'Teeth':         { key: 'structural',  color: 0xffffff, opacity: 1.0,  metal: 0.2, rough: 0.1 },
    'Suture':        { key: 'structural',  color: 0x1e293b, opacity: 1.0,  metal: 0.0, rough: 0.9 },
    'Default.001':   { key: null,          color: 0x94a3b8, opacity: 0.2,  metal: 0.0, rough: 0.5 },
};

const MAT_TO_KEY = {
    'Organ.001':    'organ',      'Lung.001':     'respiratory',
    'Intestine.001':'digestive',  'Gland.001':    'gland',
    'Bronchi.001':  'respiratory', 'Mucosa.001':   'digestive',
    'Muscles.001':  'cardiac',     'Peritoneum.001':'digestive',
    'Ligament.001': 'structural',  'Bone':         'structural',
    'Cartilage':    'structural',  'Cartilage.001':'structural',
    'Ductus.001':   'digestive',   'Suture':       'structural',
    'Teeth':        'structural',
};

const CLINICAL_INFO = {
    liver:       { label: 'Liver', system: 'Hepatic', key: 'liver', desc: 'Metabolic hub assessed via ALT/AST levels.' },
    kidney:      { label: 'Kidney', system: 'Renal', key: 'aki', desc: 'Filtration status assessed via Creatinine and eGFR.' },
    stomach:     { label: 'Stomach', system: 'Digestive', key: 'digestive', desc: 'Upper GI function and gastric acid homeostasis.' },
    intestines:  { label: 'Intestines', system: 'Digestive', key: 'digestive', desc: 'Lower GI function and nutrient absorption.' },
    cardiac:     { label: 'Heart', system: 'Cardiac', key: 'cardiac', desc: 'Myocardial status via Troponin levels.' },
    lungs:       { label: 'Lungs', system: 'Respiratory', key: 'respiratory', desc: 'Pulmonary exchange and ventilation.' },
    gland:       { label: 'Glands', system: 'Endocrine', key: 'gland', desc: 'Endocrine secretion status.' },
    structural:  { label: 'Skeleton', system: 'Structural', key: null, desc: 'Osseous framework.' },
};

let riskData = null;
let model = null;
const clickableMeshes = [];
let hoveredMesh = null;

function getRisk(key) {
    if (!key) return 0;
    return riskData?.[key]?.probability ?? 0.05;
}

// ── Load Model ────────────────────────────────────────────────────────────
function loadModel() {
    const dracoLoader = new DRACOLoader();
    dracoLoader.setDecoderPath('https://cdn.jsdelivr.net/npm/three@0.165.0/examples/jsm/libs/draco/');

    const loader = new GLTFLoader();
    loader.setDRACOLoader(dracoLoader);

    const overlay = document.createElement('div');
    overlay.style.cssText = 'position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);color:#60a5fa;font-family:Outfit,sans-serif;font-size:1rem;font-weight:600;text-align:center;pointer-events:none;z-index:10';
    overlay.innerHTML = '<div style="font-size:2.5rem;margin-bottom:8px">⚕</div>Loading Anatomy Model…';
    canvas.parentElement.appendChild(overlay);

    loader.load('models/splanchnology.glb',
        (gltf) => {
            overlay.remove();
            model = gltf.scene;

            // Auto-center and scale
            const box = new THREE.Box3().setFromObject(model);
            const center = box.getCenter(new THREE.Vector3());
            const size = box.getSize(new THREE.Vector3());
            const maxDim = Math.max(size.x, size.y, size.z);
            const scale = 3.0 / maxDim;

            model.position.sub(center.multiplyScalar(scale));
            model.scale.setScalar(scale);

            scene.add(model);

            // Read Settings
            const settings = JSON.parse(localStorage.getItem('biotwin_settings') || '{}');
            const transparencyFactor = (settings.transparency !== undefined) ? (parseFloat(settings.transparency) / 100) : 1.0;

            model.traverse(child => {
                if (!child.isMesh) return;
                const matName = Array.isArray(child.material) ? child.material[0]?.name : child.material?.name;
                const meshName = child.name; 
                
                const cfg = ANATOMY_CONFIG[matName];
                if (cfg) {
                    let sysKey = cfg.key;
                    
                    // 🎯 PRECISION ANATOMICAL MAPPING
                    const lowName = meshName.toLowerCase();
                    if (lowName.includes('kidney') || lowName.includes('renal') || meshName.includes('72') || meshName.includes('73')) {
                        sysKey = 'kidney';
                    } else if (lowName.includes('liver') || lowName.includes('hepatic') || meshName.includes('70')) {
                        sysKey = 'liver';
                    } else if (lowName.includes('heart') || lowName.includes('cardiac') || meshName.includes('69')) {
                        sysKey = 'cardiac';
                    } else if (lowName.includes('lung') || lowName.includes('pulmonary') || meshName.includes('62') || meshName.includes('63') || meshName.includes('64')) {
                        sysKey = 'lungs';
                    } else if (lowName.includes('stomach') || lowName.includes('gastric') || meshName.includes('48')) {
                        sysKey = 'stomach';
                    } else if (lowName.includes('intestine') || lowName.includes('colon') || meshName.includes('53') || meshName.includes('54') || meshName.includes('55') || matName === 'Intestine.001') {
                        if (lowName.includes('stomach')) sysKey = 'stomach';
                        else sysKey = 'intestines';
                    }

                    child.userData.sysKey = sysKey;
                    child.userData.matName = matName;
                    
                    if (sysKey && sysKey !== 'structural') {
                        clickableMeshes.push(child);
                    }

                    // Apply Global Transparency for non-organs (Bones/Skeleton)
                    let opacity = cfg.opacity;
                    if (matName === 'Bone' || matName === 'Cartilage' || cfg.key === 'structural') {
                        opacity *= transparencyFactor;
                    }

                    // Force High-Fidelity Anatomical Material
                    const mat = new THREE.MeshStandardMaterial({
                        color: cfg.color,
                        transparent: opacity < 1.0,
                        opacity: opacity,
                        metalness: cfg.metal || 0.1,
                        roughness: cfg.rough || 0.7,
                        side: THREE.DoubleSide
                    });
                    mat.name = matName;
                    child.material = mat;
                }
            });

            applyRiskColors();
            buildOrganList();
            buildSystemStatus();
        },
        (xhr) => {
            if (xhr.total) {
                const pct = Math.round((xhr.loaded / xhr.total) * 100);
                overlay.innerHTML = `<div style="font-size:2.5rem;margin-bottom:8px">⚕</div>Loading Model… ${pct}%`;
            }
        },
        (err) => { console.error('GLB Error:', err); }
    );
}

function applyRiskColors() {
    if (!model) return;
    model.traverse(child => {
        if (!child.isMesh) return;
        const sysKey = child.userData.sysKey;
        if (!sysKey || sysKey === 'structural') return;
        const info = CLINICAL_INFO[sysKey];
        if (!info || !info.key) return;
        const p = getRisk(info.key);

        const updateMat = m => {
            if (!m) return;
            if (m.emissive) {
                if (p < 0.15) {
                    m.emissiveIntensity = 0;
                } else {
                    m.emissive.setHex(riskHex(p));
                    m.emissiveIntensity = p > 0.6 ? 1.0 : 0.4;
                }
            }
        };
        if (Array.isArray(child.material)) child.material.forEach(updateMat);
        else updateMat(child.material);
    });
}

// ── UI Builders ───────────────────────────────────────────────────────────
function buildOrganList() {
    const seen = new Set();
    const rows = [];
    Object.entries(CLINICAL_INFO).forEach(([sysKey, info]) => {
        if (seen.has(sysKey) || sysKey === 'structural' || sysKey === 'gland') return;
        seen.add(sysKey);
        const p = getRisk(info.key);
        rows.push(`<div class="organ-pill" onclick="selectSystem('${sysKey}')">
            <span class="organ-dot" style="background:${riskColor(p)}"></span>
            <span class="organ-name">${info.system}</span>
            <span class="organ-status ${riskCls(p)}">${riskLabel(p)}</span>
        </div>`);
    });
    const el = document.getElementById('organ-list');
    if (el) el.innerHTML = rows.join('');
}

window.selectSystem = function (sysKey) {
    const info = CLINICAL_INFO[sysKey];
    if (!info) return;
    const p = getRisk(info.key);
    const d = riskData;
    const expl = d?.[info.key]?.clinical_explanation || info.desc;
    const factors = d?.[info.key]?.top_factors || [];

    // Map system keys to relevant biomarkers
    const systemBiomarkers = {
        liver:      ['alt', 'ast'],
        kidney:     ['creatinine'],
        cardiac:    ['troponin'],
        lungs:      ['age'],
        stomach:    ['glucose', 'hba1c'],
        intestines: ['glucose', 'cholesterol']
    };

    const bm = (typeof BioTwinStorage !== 'undefined' && BioTwinStorage.getBiomarkers()) || {};
    const relevantBMs = systemBiomarkers[sysKey] || [];

    const detailPanel = document.getElementById('detail-panel');
    if (!detailPanel) return;
    detailPanel.style.display = 'block';
    document.getElementById('detail-title').innerText = info.label + ' Status Analysis';
    
    let html = `
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:15px;padding:12px;background:#f8fafc;border-radius:16px">
            <div style="font-size:2rem;font-weight:800;color:${riskColor(p)}">${Math.round(p * 100)}%</div>
            <div>
                <div style="font-size:0.75rem;color:#64748b;font-weight:700;text-transform:uppercase">Risk Level</div>
                <div style="font-weight:700;color:${riskColor(p)}">${riskLabel(p)}</div>
            </div>
        </div>
        
        <div style="margin-bottom:20px">
            <h5 style="font-size:0.85rem;margin-bottom:8px;color:#0f172a">Clinical Parameters</h5>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">
                ${relevantBMs.map(k => `
                    <div style="background:#f1f5f9;padding:10px;border-radius:12px">
                        <div style="font-size:0.65rem;color:#64748b;text-transform:uppercase">${k}</div>
                        <div style="font-weight:700;font-size:0.9rem">${bm[k] || '—'}</div>
                    </div>
                `).join('')}
            </div>
        </div>

        <h5 style="font-size:0.85rem;margin-bottom:8px;color:#0f172a">AI Diagnostic Analysis</h5>
        <p style="font-size:0.79rem;color:#475569;line-height:1.6;margin-bottom:15px;background:#eff6ff;padding:12px;border-radius:12px;border-left:4px solid #3b82f6">${expl}</p>
        
        <h5 style="font-size:0.85rem;margin-bottom:8px;color:#0f172a">Impact Factors</h5>
        ${factors.slice(0, 3).map(f => `
            <div style="margin-bottom:10px">
                <div style="display:flex;justify-content:space-between;font-size:0.77rem;margin-bottom:4px">
                    <span style="font-weight:600">${f.name}</span>
                    <span style="color:#64748b;font-weight:700">${Math.round((f.impact || 0) * 100)}%</span>
                </div>
                <div style="height:6px;background:#f1f5f9;border-radius:3px">
                    <div style="width:${Math.round((f.impact || 0) * 100)}%;height:100%;background:${riskColor(p)};border-radius:3px"></div>
                </div>
            </div>`).join('')}`;

    document.getElementById('detail-body').innerHTML = html;

    if (model) {
        model.traverse(child => {
            if (!child.isMesh) return;
            const ck = child.userData.sysKey;
            if (!ck || ck === 'structural') return;
            const mats = Array.isArray(child.material) ? child.material : [child.material];
            mats.forEach(m => { if (m) m.emissiveIntensity = ck === sysKey ? 1.0 : 0.05; });
        });
    }
};

function buildBiomarkers(bm) {
    const el = document.getElementById('biomarker-list');
    if (!el) return;
    const rows = [
        { l: 'Creatinine', v: bm.creatinine, u: 'mg/dL' },
        { l: 'ALT', v: bm.alt, u: 'U/L' },
        { l: 'AST', v: bm.ast, u: 'U/L' },
        { l: 'Troponin', v: bm.troponin, u: 'ng/mL' },
        { l: 'Age', v: bm.age, u: 'yrs' },
    ];
    el.innerHTML = rows.map(r => `
        <div class="biomarker-row">
            <span class="bm-label">${r.l}</span>
            <span class="bm-val">${r.v || '—'}<span class="bm-unit"> ${r.u}</span></span>
        </div>`).join('');
}

function buildSystemStatus() {
    const oh = riskData?.organ_health;
    const el = document.getElementById('system-status');
    if (!oh || !el) return;
    const idx = oh.overall_model_risk_index || 0;
    el.innerHTML = `<div style="font-size:1.8rem;font-weight:800;color:${riskColor(idx)}">${Math.round(idx * 100)}%</div>
                    <div style="font-weight:600;font-size:0.85rem">Systemic Risk Index</div>`;
}

// ── Interactions ──────────────────────────────────────────────────────────
const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();
const card = document.getElementById('hover-card');

renderer.domElement.addEventListener('mousemove', (e) => {
    const r = canvas.getBoundingClientRect();
    mouse.x = ((e.clientX - r.left) / r.width) * 2 - 1;
    mouse.y = -((e.clientY - r.top) / r.height) * 2 + 1;
    raycaster.setFromCamera(mouse, camera);
    
    // Check for hits among clickable meshes
    const hits = raycaster.intersectObjects(clickableMeshes, false);
    
    if (hits.length) {
        const obj = hits[0].object;
        const sysKey = obj.userData.sysKey;
        const info = CLINICAL_INFO[sysKey];
        
        if (info && card) {
            // Show the specific organ name (e.g., Kidney) instead of generic category
            document.getElementById('hc-name').innerText = info.label;
            const p = getRisk(info.key);
            document.getElementById('hc-risk').innerText = `${riskLabel(p)} (${Math.round(p * 100)}%)`;
            document.getElementById('hc-risk').className = `hc-risk ${riskCls(p)}`;
            card.style.display = 'block';
            card.style.left = `${e.clientX - r.left + 16}px`;
            card.style.top = `${e.clientY - r.top - 24}px`;
            
            canvas.style.cursor = 'pointer';
            hoveredMesh = obj;
        }
    } else {
        if (card) card.style.display = 'none';
        canvas.style.cursor = 'default';
        hoveredMesh = null;
    }
});

renderer.domElement.addEventListener('click', () => { if (hoveredMesh) selectSystem(hoveredMesh.userData.sysKey); });

// ── Controls ──────────────────────────────────────────────────────────────
document.getElementById('btn-reset').onclick = () => {
    camera.position.set(0, 1.5, 4);
    controls.target.set(0, 0, 0);
    controls.update();
};
document.getElementById('btn-auto').onclick = () => {
    controls.autoRotate = !controls.autoRotate;
    document.getElementById('btn-auto').innerText = controls.autoRotate ? '⏸' : '▶';
};

function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
}

async function loadData() {
    const bm = (typeof BioTwinStorage !== 'undefined' && BioTwinStorage.getBiomarkers()) || { creatinine: 1.1, alt: 34, ast: 28, age: 45 };
    buildBiomarkers(bm);
    try {
        const res = await fetch('http://127.0.0.1:8000/api/v1/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(bm)
        });
        if (res.ok) riskData = await res.json();
    } catch (e) { console.warn('Offline'); }
    applyRiskColors();
    buildOrganList();
    buildSystemStatus();
}

window.addEventListener('resize', () => {
    camera.aspect = W() / H();
    camera.updateProjectionMatrix();
    renderer.setSize(W(), H());
});

loadModel();
loadData();
animate();
