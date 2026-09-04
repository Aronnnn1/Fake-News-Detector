// Loader, Copy, Reveal, Scroll Progress, Section Transitions

document.addEventListener("DOMContentLoaded", () => {

    // FORM LOADER
    const form = document.getElementById("urlForm");
    const btn = document.getElementById("analyzeBtn");
  
    if (form) {
      form.addEventListener("submit", () => {
        btn.disabled = true;
        btn.innerHTML = "Analyzing...";
        showLoader();
      });
    }
  
    // TIMELINE reveal
    initRevealOnScroll();
  
    // SECTION transitions
    initSectionTransitions();
  
    // Scroll Progress Bar
    initScrollProgress();
  });
  
  // ================= LOADER ==================
  function showLoader() {
    if (document.getElementById("fnd-loader")) return;
  
    const overlay = document.createElement("div");
    overlay.id = "fnd-loader";
    overlay.style.position = "fixed";
    overlay.style.inset = 0;
    overlay.style.background = "rgba(18,18,18,0.85)";
    overlay.style.zIndex = 1050;
    overlay.style.display = "flex";
    overlay.style.justifyContent = "center";
    overlay.style.alignItems = "center";
  
    overlay.innerHTML = `
      <div style="text-align:center;color:white;">
        <div style="
          width:110px;
          height:110px;
          border-radius:999px;
          background:radial-gradient(circle at 30% 30%, rgba(255,31,143,0.25), rgba(255,31,143,0.08));
          box-shadow:0 8px 30px rgba(255,31,143,0.12);
          display:inline-flex;
          align-items:center;
          justify-content:center;
        ">
          <svg width="48" height="48" viewBox="0 0 24 24">
            <path d="M12 2L15 8L22 9L17 14L18 21L12 18L6 21L7 14L2 9L9 8L12 2Z"
             stroke="white" stroke-width="0.6" fill="rgba(255,255,255,0.02)" />
          </svg>
        </div>
        <div style="margin-top:18px;font-size:18px;">
          Analyzing article...<br>
          <small style="color:#cfcfcf;">Extracting text · Running BERT · Evaluating</small>
        </div>
      </div>`;
    document.body.appendChild(overlay);
  }
  
  // ================= COPY RESULT ==================
  function copyResult() {
    const badgeText = document.querySelector(".result-badge")?.innerText || "";
    const confidence = document.querySelector(".progress-bar")?.innerText || "";
    navigator.clipboard.writeText(`FakeNewsDetect: ${badgeText} — ${confidence}`);
  }
  
  // ================= TIMELINE REVEAL ==================
  function initRevealOnScroll() {
    const steps = document.querySelectorAll(".timeline-step");
    if (!steps.length) return;
  
    const io = new IntersectionObserver(entries => {
      entries.forEach(e => {
        if (e.isIntersecting) e.target.classList.add("visible");
      });
    }, { threshold: 0.2 });
  
    steps.forEach(s => io.observe(s));
  }
  
  // ================= SECTION REVEAL ==================
  function initSectionTransitions() {
    const elems = document.querySelectorAll(".section-transition");
    if (!elems.length) return;
  
    const io = new IntersectionObserver(entries => {
      entries.forEach(e => {
        if (e.isIntersecting) e.target.classList.add("visible");
      });
    }, { threshold: 0.15 });
  
    elems.forEach(el => io.observe(el));
  }
  
  // ================= SCROLL PROGRESS ==================
  function initScrollProgress() {
    const progress = document.createElement("div");
    progress.id = "scroll-progress";
    document.body.appendChild(progress);
  
    window.addEventListener("scroll", () => {
      const pageHeight = document.documentElement.scrollHeight - window.innerHeight;
      const scrollPos = window.scrollY;
      const percentage = (scrollPos / pageHeight) * 100;
      progress.style.width = `${percentage}%`;
    });
  }
  