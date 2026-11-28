/* Comportamento comum às páginas das peças.
   - Computador: mostra um cartão com QR code para abrir a peça no telemóvel e ver em AR.
   - Telemóvel vindo do QR ou do botão de uma loja (?ar=1): destaca o botão "Ver na minha sala".
   - Dentro do botão de uma loja (?embed=1): esconde cabeçalho e ficha, o 3D ocupa tudo. */
(function () {
  const q = new URLSearchParams(location.search);
  const mobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) ||
    (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const css = document.createElement("style");
  css.textContent = `
  .qrcard{position:absolute;right:14px;top:14px;z-index:5;display:flex;gap:12px;align-items:center;max-width:300px;
    background:var(--panel,#fff);border:1px solid var(--line,#ccc);border-radius:12px;padding:10px 12px;box-shadow:0 6px 24px rgba(0,0,0,.12)}
  .qrcard img{width:96px;height:96px;background:#fff;border-radius:6px;padding:4px;flex:none}
  .qrcard b{display:block;font:600 15px/1.25 "Inter Tight",Inter,sans-serif;margin-bottom:4px}
  .qrcard span{font-size:13px;line-height:1.35;color:var(--muted,#555)}
  .qrcard button{position:absolute;top:2px;right:4px;min-height:0;padding:2px 6px;border:0;background:none;font-size:16px;color:var(--muted,#555);cursor:pointer}
  @keyframes arpulse{0%,100%{box-shadow:0 0 0 0 rgba(232,37,26,.55)}50%{box-shadow:0 0 0 14px rgba(232,37,26,0)}}
  .ar.destaque{animation:arpulse 1.4s ease-out 4;font-size:17px!important;min-height:52px!important;padding:0 22px!important}
  html.embed .band:first-of-type{padding:0!important}
  html.embed .head,html.embed .band:not(:first-of-type),html.embed .hint{display:none!important}
  html.embed .stage{margin:0!important;border:0!important;border-radius:0!important}
  html.embed model-viewer{height:100vh!important}
  html.embed body{background:transparent}
  @media (max-width:760px){.qrcard{display:none}}`;
  document.head.appendChild(css);

  if (q.get("embed") === "1") document.documentElement.classList.add("embed");

  window.addEventListener("DOMContentLoaded", () => {
    const stage = document.querySelector(".stage");
    if (!stage) return;
    if (!mobile && q.get("embed") !== "1") {
      const c = document.createElement("div");
      c.className = "qrcard";
      c.innerHTML = `<img src="qr.svg" alt="QR code para abrir esta peça no telemóvel">
        <div><b>Ver na sua casa</b><span>Aponte a câmara do telemóvel ao código e carregue em "Ver na minha sala".</span></div>
        <button type="button" aria-label="Fechar">×</button>`;
      c.querySelector("button").onclick = () => c.remove();
      stage.appendChild(c);
    }
    if (mobile && q.get("ar") === "1") {
      const go = () => { const b = document.querySelector(".ar"); if (b) b.classList.add("destaque"); };
      setTimeout(go, 300);
      stage.scrollIntoView({ block: "center" });
    }
  });
})();
