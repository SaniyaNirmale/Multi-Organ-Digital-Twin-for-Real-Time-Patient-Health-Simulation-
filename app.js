/**
 * app.js
 * Core frontend logic for BioTwin Platform
 */

document.addEventListener('DOMContentLoaded', () => {
    console.log('BioTwin Frontend Initialized');

    const btnStart = document.getElementById('btn-start');
    
    if (btnStart) {
        btnStart.addEventListener('click', () => {
            // Add a subtle ripple effect or transition before navigating
            btnStart.style.transform = 'scale(0.95)';
            setTimeout(() => {
                btnStart.style.transform = 'scale(1)';
            }, 100);
        });
    }

    // Add subtle parallax effect to the hero visual
    const heroVisual = document.querySelector('.hero-visual');
    if (heroVisual) {
        window.addEventListener('mousemove', (e) => {
            const moveX = (e.clientX - window.innerWidth / 2) * 0.01;
            const moveY = (e.clientY - window.innerHeight / 2) * 0.01;
            heroVisual.style.transform = `translate(${moveX}px, calc(-50% + ${moveY}px))`;
        });
    }
});
