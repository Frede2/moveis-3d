/* Botão "Ver em 3D e na minha sala" para colar na página de produto de qualquer loja online.
   Uso:
     <div class="moveis3d" data-peca="cadeira"></div>
     <script src="https://frede2.github.io/moveis-3d/ar.js" defer></script>
   Opcional: data-texto="Ver em 3D", data-cor="#e8251a".
   Telemóvel: abre a peça em 3D com o botão de AR destacado.
   Computador: abre uma janela com o 3D a rodar e um QR code para continuar no telemóvel. */
(function () {
  const BASE = (document.currentScript && document.currentScript.src.replace(/ar\.js.*$/, "")) || "https://frede2.github.io/moveis-3d/";
  const mobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const CSS = `
  :host{all:initial;font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif}
  .btn{display:inline-flex;align-items:center;gap:10px;min-height:48px;padding:0 20px;border-radius:10px;border:0;cursor:pointer;
    background:var(--c);color:#fff;font:600 16px/1 Inter,system-ui,sans-serif;box-shadow:0 2px 10px rgba(0,0,0,.15)}
  .btn:hover{filter:brightness(1.07)} .btn:focus-visible{outline:3px solid #000;outline-offset:2px}
  .btn svg{width:22px;height:22px;flex:none}
  .ov{position:fixed;inset:0;z-index:2147483000;background:rgba(10,12,14,.62);display:flex;align-items:center;justify-content:center;padding:16px}
  .box{position:relative;display:grid;grid-template-columns:minmax(0,1fr) 260px;width:min(1080px,100%);height:min(680px,92vh);
    background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 20px 60px rgba(0,0,0,.35)}
  iframe{width:100%;height:100%;border:0;background:#eef1f3}
  .side{padding:26px 22px;display:flex;flex-direction:column;gap:14px;border-left:1px solid #e3e6e9;color:#14171a}
  .side h2{margin:0;font:600 21px/1.2 Inter,system-ui,sans-serif}
  .side p{margin:0;font-size:14px;line-height:1.45;color:#4a535b}
  .side img{width:100%;max-width:210px;background:#fff;border:1px solid #e3e6e9;border-radius:10px;padding:8px;align-self:center}
  .side a{color:#14171a;font-size:13px}
  .x{position:absolute;top:10px;right:12px;width:36px;height:36px;border-radius:50%;border:0;background:#f1f3f5;font-size:20px;cursor:pointer;color:#14171a}
  @media (max-width:760px){.box{grid-template-columns:1fr;grid-template-rows:1fr auto}.side{border:0}.side img{display:none}}`;
  const ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><path d="M12 2 3 7v10l9 5 9-5V7z"/><path d="m3 7 9 5 9-5M12 12v10"/></svg>`;

  function mount(el) {
    if (el.dataset.m3d) return; el.dataset.m3d = "1";
    const peca = el.dataset.peca; if (!peca) return;
    const url = BASE + peca + "/";
    const root = el.attachShadow({ mode: "open" });
    root.innerHTML = `<style>${CSS}</style><button class="btn" type="button" style="--c:${el.dataset.cor || "#e8251a"}">${ICON}<span>${el.dataset.texto || "Ver em 3D e na minha sala"}</span></button>`;
    root.querySelector(".btn").addEventListener("click", () => {
      if (mobile) { location.href = url + "?ar=1"; return; }
      const ov = document.createElement("div"); ov.className = "ov";
      ov.innerHTML = `<div class="box" role="dialog" aria-modal="true" aria-label="Ver em 3D">
        <iframe src="${url}?embed=1" title="Modelo 3D" allow="xr-spatial-tracking; fullscreen"></iframe>
        <div class="side"><h2>Veja na sua casa</h2>
          <p>Rode o modelo com o rato. Para o pôr na sua sala em tamanho real, aponte a câmara do telemóvel a este código.</p>
          <img src="${url}qr.svg" alt="QR code para abrir no telemóvel">
          <p>Ou abra no telemóvel: <a href="${url}" target="_blank" rel="noopener">${url.replace("https://", "")}</a></p></div>
        <button class="x" type="button" aria-label="Fechar">×</button></div>`;
      const close = () => { ov.remove(); document.removeEventListener("keydown", esc); };
      const esc = (e) => { if (e.key === "Escape") close(); };
      ov.addEventListener("click", (e) => { if (e.target === ov) close(); });
      ov.querySelector(".x").addEventListener("click", close);
      document.addEventListener("keydown", esc);
      root.appendChild(ov);
      ov.querySelector(".x").focus();
    });
  }
  const run = () => document.querySelectorAll(".moveis3d[data-peca]").forEach(mount);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", run); else run();
})();
