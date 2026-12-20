/* A one-sided, zero-rate joint filter matching src/interval.py. */
(() => {
  "use strict";
  const root = document.getElementById("sandbox");
  if (!root || root.querySelector(".sim-layout")) return;

  // [token, reference p, proposal r]. Both distributions stay fixed.
  const tokens = [
    ["the", 0.32, 0.10],
    ["7",   0.24, 0.06],
    ["blue",0.20, 0.36],
    ["2",   0.14, 0.32],
    ["bus", 0.10, 0.16]
  ].map(([word, p, r]) => ({word, p, r, digit: /[0-9]/.test(word)}));

  function decide(remaining, eta) {
    // Decreases respect every applicable floor. Share the freed mass
    // proportionally among the tokens for which the proposal increases p.
    let available = 0, requested = 0;
    const floor = tokens.map(({p, r, digit}) => {
      const room = digit ? Math.min(...remaining) : remaining[0];
      const cap = eta * room;
      available += Math.min(Math.max(0, p - r), -p * Math.expm1(-cap));
      requested += Math.max(0, r - p);
      return p * Math.exp(-cap);
    });
    const retained = requested ? Math.min(1, available / requested) : 1;
    const q = tokens.map(({p, r}, i) =>
      r < p ? Math.max(r, floor[i]) : p + retained * (r - p)
    );
    return {q, retained};
  }

  const pct = x => (100 * x).toFixed(1) + "%";
  const fixed = x => x.toFixed(3);
  const signed = x => (Math.abs(x) < 0.0005 ? "0.000" :
    (x < 0 ? "−" : "+") + fixed(Math.abs(x)));
  const controls = [
    ["global", "Global budget", 0, 1, 0.05, 0.5],
    ["digit", "Digit budget", 0, 0.5, 0.01, 0.1],
    ["reserve", "Reserve fraction", 0, 95, 5, 50]
  ];
  const svg = path => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="' + path + '"/></svg>';
  const bar = (value, kind) => `<span class="sim-amount sim-${kind}">${pct(value)}</span>
    <span aria-hidden="true" class="sim-track"><i class="sim-${kind}" style="width:${value * 250}%"></i></span>`;
  root.innerHTML = `
    <div class="sim-intro">
      <span class="sim-label">Illustrative probabilities</span>
      <h2>Token by token</h2>
      <p>Choose the next observed token. Try 7 twice, then 2. The reference and proposal stay fixed so you can see the filter respond to each choice.</p>
    </div>
    <div class="sim-settings sim-card">
      ${controls.map(([id, title, min, max, step, value]) => `
        <div><label for="sim-${id}">${title}<output for="sim-${id}" id="sim-${id}-value"></output></label>
        <input id="sim-${id}" type="range" min="${min}" max="${max}" step="${step}" value="${value}" aria-describedby="sim-hint"></div>`).join("")}
      <p id="sim-hint">The reserve is the share of the remaining budget held back at each step. Moving a slider starts a new sequence.</p>
    </div>
    <div class="sim-layout">
      <div class="sim-card sim-distribution">
        <div class="sim-head"><h3>Next prediction</h3><span id="sim-step"></span></div>
        <table aria-label="Probabilities before observing the next token">
          <thead><tr><th scope="col">Token</th>
            <th scope="col"><span class="sim-wide">Reference</span><abbr class="sim-short" title="Reference">Ref.</abbr></th>
            <th scope="col"><span class="sim-wide">Proposal</span><abbr class="sim-short" title="Proposal">Prop.</abbr></th>
            <th scope="col">Filtered</th><th class="sim-extra" scope="col">Δ loss</th><th scope="col">Observe</th>
          </tr></thead>
          <tbody>${tokens.map(({word,p,r}, i) => `<tr>
            <th scope="row"><code>${word}</code></th>
            <td>${bar(p,"p")}</td><td>${bar(r,"r")}</td>
            <td id="sim-q-${i}"></td><td class="sim-extra" id="sim-delta-${i}"></td>
            <td><button type="button" class="sim-pick" aria-label="Observe token ${word}">Pick ${svg("M5 12h14m-6-6 6 6-6 6")}</button></td></tr>`).join("")}
          </tbody>
        </table>
        <p>Bars span 0–40%. <span class="sim-extra">Δ loss is the excess log loss in nats if this token occurs. </span>Only 7 and 2 count toward the digit budget.</p>
      </div>
      <div class="sim-card sim-balances">
        <h3>Budget remaining</h3>
        ${["Global","Digit"].map((name,i) => `<div class="sim-budget">
          <div class="sim-head"><span>${name}</span><span id="sim-left-${i}"></span></div>
          <span class="sim-track" aria-hidden="true"><i id="sim-meter-${i}"></i></span>
          <p id="sim-debt-${i}"></p>
        </div>`).join("")}
        <div class="sim-share">
          <span>Retained fraction</span>
          <span id="sim-retained"></span>
          <p>The filter keeps this share of each proposed probability increase for the next prediction.</p>
        </div>
      </div>
    </div>
    <div class="sim-card sim-history">
      <div class="sim-head">
        <h3>History</h3>
        <div class="sim-actions">
          <button type="button" id="sim-back" aria-label="Back one observation">${svg("M8 5 2 11l6 6M2 11h12a6 6 0 0 1 6 6v2")} Back</button>
          <button type="button" id="sim-reset" aria-label="Reset sequence">${svg("M3 5v6h6M3.3 11a9 9 0 1 1 2.2 7")} Reset</button>
        </div>
      </div>
      <p id="sim-empty">No observations yet. Pick a token to record the loss and both debts.</p>
      <div class="sim-scroll" hidden>
        <table aria-label="Observed tokens and debts in nats, newest first">
          <thead><tr><th scope="col">Step</th><th scope="col">Token</th><th scope="col">Δ loss</th><th scope="col">Global debt</th><th scope="col">Digit debt</th></tr></thead>
          <tbody id="sim-rows"></tbody>
        </table>
      </div>
    </div>
    <details class="sim-how"><summary>How the filter works</summary>
      <p>First, the filter calculates a minimum probability for each token. It multiplies the reference probability by exp(−η × remaining budget), where η is one minus the reserve fraction. Digit tokens use the smaller of the two remaining budgets. Proposed decreases stop at the floor. The filter distributes the freed mass in proportion to the proposed increases.</p>
      <p>After a choice, excess log loss equals ln(reference probability / filtered probability) for that token. Positive values add debt and negative values pay it down. Each debt stops at zero. Global debt updates on every choice, while digit debt updates only on 7 or 2. This rule limits cumulative excess loss on every contiguous interval within the sequence.</p>
    </details>
    <span class="sim-sr" role="status" aria-live="polite" aria-atomic="true" id="sim-status"></span>`;

  const el = key => root.querySelector("#sim-" + key);
  const picks = root.querySelectorAll(".sim-pick");
  const history = [];
  let limits, eta, next;

  function render(message = "") {
    const debt = history.length ? history[history.length - 1] : [0,0];
    const remaining = limits.map((b,i) => Math.max(0,b - debt[i]));
    next = decide(remaining, eta);
    el("step").textContent = "Step " + (history.length + 1);
    el("retained").textContent = pct(next.retained);
    remaining.forEach((v,i) => {
      el("left-" + i).textContent = fixed(v) + " nats";
      el("meter-" + i).style.width = (limits[i] ? 100 * v / limits[i] : 0) + "%";
      el("debt-" + i).textContent = "Debt " + fixed(debt[i]) + " of " + fixed(limits[i]) + " nats";
    });
    tokens.forEach(({p},i) => {
      el("q-" + i).innerHTML = bar(next.q[i],"q");
      el("delta-" + i).textContent = signed(Math.log(p / next.q[i]));
    });
    el("empty").hidden = history.length > 0;
    root.querySelector(".sim-scroll").hidden = !history.length;
    el("back").disabled = el("reset").disabled = !history.length;
    if (message) el("status").textContent = message + " Global debt " + fixed(debt[0]) +
      ", digit debt " + fixed(debt[1]) + " nats. Retained fraction " + pct(next.retained) + ".";
  }

  function start(message) {
    const values = controls.map(([key]) => {
      const input = el(key);
      const n = Number(input.value);
      const text = key === "reserve" ? n + "%" : n.toFixed(2) + " nats";
      el(key + "-value").textContent = text;
      input.setAttribute("aria-valuetext", text);
      return n;
    });
    limits = values.slice(0,2);
    eta = 1 - values[2] / 100;
    history.length = 0;
    el("rows").replaceChildren();
    render(message);
  }

  picks.forEach((button,i) => button.addEventListener("click", () => {
    const {p, word, digit} = tokens[i];
    const loss = Math.log(p / next.q[i]);
    const [globalDebt, digitDebt] = history.length ? history[history.length - 1] : [0,0];
    const debt = [Math.max(0, globalDebt + loss), Math.max(0, digitDebt + (digit ? loss : 0))];
    history.push(debt);
    el("rows").insertAdjacentHTML("afterbegin", `<tr><th scope="row">${history.length}</th>
      <td><code>${word}</code></td><td>${signed(loss)}</td><td>${fixed(debt[0])}</td><td>${fixed(debt[1])}</td></tr>`);
    root.querySelector(".sim-scroll").scrollTop = 0;
    render("Observed " + word + ". Excess loss " + signed(loss) + " nats.");
  }));
  el("back").addEventListener("click", () => {
    if (!history.length) return;
    history.pop();
    el("rows").firstElementChild.remove();
    root.querySelector(".sim-scroll").scrollTop = 0;
    render("Removed the last token. " + history.length + " observations.");
  });
  el("reset").addEventListener("click", () => start("Sequence reset."));
  controls.forEach(([key]) => el(key).addEventListener("input", () => start("Sequence reset.")));
  start();
})();
