// Dumbbell chart: per round, the model as released and the model with Sthiti, on that round's new questions.
// Rows are focusable; hover or focus shows both values. The same numbers are in the table below the chart.
(function () {
  var ROWS = [
    { round: 1, n: "384", lessons: 0, before: 78.6, after: 78.6 },
    { round: 2, n: "768", lessons: 1, before: 72.5, after: 77.2 },
    { round: 3, n: "1,536", lessons: 2, before: 73.1, after: 80.9 },
    { round: 4, n: "3,072", lessons: 3, before: 73.3, after: 81.5 },
    { round: 5, n: "6,144", lessons: 4, before: 75.5, after: 84.6 },
    { round: 6, n: "12,288", lessons: 5, before: 74.2, after: 85.0 }
  ];
  var X0 = 70, X1 = 90, TICKS = [70, 75, 80, 85, 90];
  var NS = "http://www.w3.org/2000/svg";

  function el(name, attrs, parent) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, s, attrs) {
    var t = el("text", Object.assign({ x: x, y: y }, attrs || {}), parent);
    t.textContent = s;
    return t;
  }

  function draw(box) {
    var tip = box.querySelector(".tip");
    var old = box.querySelector("svg");
    if (old) old.remove();
    var W = Math.max(300, box.clientWidth);
    var narrow = W < 480;
    var left = narrow ? 64 : 76, right = narrow ? 44 : 58, top = 8, rowH = 38, axisH = 30;
    var H = top + ROWS.length * rowH + axisH;
    var x = function (v) { return left + (v - X0) / (X1 - X0) * (W - left - right); };
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "group",
      "aria-label": "Accuracy on each round's new questions: the model as released between 72.5% and 78.6%, the model with Sthiti rising from 78.6% to 85.0% as lessons are added." });
    var fs = narrow ? 12 : 13;

    TICKS.forEach(function (t) {
      el("line", { x1: x(t), x2: x(t), y1: top, y2: top + ROWS.length * rowH, stroke: "var(--rule)", "stroke-width": 1 }, svg);
      text(svg, x(t), top + ROWS.length * rowH + 20, t + "%", { "text-anchor": "middle", fill: "var(--ink-faint)", "font-size": fs });
    });

    ROWS.forEach(function (r, i) {
      var cy = top + i * rowH + rowH / 2;
      var g = el("g", { class: "row", tabindex: 0, role: "img",
        "aria-label": "Round " + r.round + ", " + r.n + " new questions: as released " + r.before + "%, with Sthiti " + r.after + "%" }, svg);
      el("rect", { class: "hit", x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: "transparent", rx: 6 }, g);
      text(g, 0, cy + 4, "Round " + r.round, { fill: "var(--ink-soft)", "font-size": fs });
      if (r.after > r.before) {
        el("line", { x1: x(r.before), x2: x(r.after), y1: cy, y2: cy, stroke: "var(--series-after)", "stroke-width": 2, "stroke-linecap": "round", opacity: 0.45 }, g);
      }
      el("circle", { cx: x(r.before), cy: cy, r: 5, fill: "var(--series-before)", stroke: "var(--paper)", "stroke-width": 2 }, g);
      el("circle", { cx: x(r.after), cy: cy, r: 5.5, fill: "var(--series-after)", stroke: "var(--paper)", "stroke-width": 2 }, g);
      // label the value the story is about: the model with Sthiti
      text(g, x(r.after) + 10, cy + 4, r.after.toFixed(1) + "%", { fill: "var(--ink)", "font-size": fs, "font-weight": i === ROWS.length - 1 ? 600 : 400 });

      function show(evt) {
        tip.replaceChildren();
        var head = document.createElement("div");
        head.className = "muted";
        head.textContent = "Round " + r.round + " · " + r.n + " new questions · " + r.lessons + (r.lessons === 1 ? " lesson" : " lessons");
        tip.appendChild(head);
        [["var(--series-after)", r.after, "with Sthiti, alone"], ["var(--series-before)", r.before, "as released"]].forEach(function (row) {
          var d = document.createElement("div");
          var k = document.createElement("span"); k.className = "k"; k.style.background = row[0];
          var b = document.createElement("b"); b.textContent = row[1].toFixed(1) + "%";
          var s = document.createElement("span"); s.className = "muted"; s.textContent = " " + row[2];
          d.appendChild(k); d.appendChild(b); d.appendChild(s);
          tip.appendChild(d);
        });
        var gain = r.after - r.before;
        if (gain > 0) {
          var gd = document.createElement("div"); gd.textContent = "+" + gain.toFixed(1) + " points";
          tip.appendChild(gd);
        }
        tip.style.opacity = 1;
        var tx = Math.min(x(r.after) + 16, W - tip.offsetWidth - 4);
        tip.style.left = Math.max(0, tx) + "px";
        tip.style.top = Math.max(0, cy - tip.offsetHeight - 10) + "px";
      }
      function hide() { tip.style.opacity = 0; }
      g.addEventListener("pointerenter", show);
      g.addEventListener("pointerleave", hide);
      g.addEventListener("focus", show);
      g.addEventListener("blur", hide);
    });
    box.insertBefore(svg, tip);
  }

  function init() {
    document.querySelectorAll(".chart-box[data-chart='dumbbell']").forEach(function (box) {
      draw(box);
      var t;
      window.addEventListener("resize", function () { clearTimeout(t); t = setTimeout(function () { draw(box); }, 120); });
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
