"""
Drawing the trends by hand (Virtual Lab, teaching mode).

A small inline custom component (Streamlit Custom Components v2): an SVG chart
with one point per period, where the student paints the curve chosen in the
app (control, treated, or the treated group's counterfactual) by holding the
mouse button, or a finger, and moving across the periods. Skipped periods
between two pointer positions are filled by straight lines, so a quick stroke
still sets every period. The curves go back to Python when the stroke ends,
tagged with the version of the drawing they were made on.

What the chart shows:
- the counterfactual can only be drawn from the treatment period on: before
  it, it is the treated curve itself;
- the shaded band between the treated curve and its counterfactual is the
  true effect;
- a grey dotted line is the counterfactual difference-in-differences assumes,
  the control curve shifted by the pre-period gap: the bias is the average
  distance between it and the counterfactual drawn;
- the true effect, what DiD estimates on average and the bias are recomputed
  while drawing, with the formulas of simulation_engine.drawn_world;
- after a world is generated from this drawing, the group means of the data
  are shown as dots;
- "Undo" restores the curves as they were before the last stroke.
"""
from __future__ import annotations

import streamlit as st

from causal_lab.simulation_engine.drawn_world import CURVES, Drawing
from causal_lab.ui import style

Y_RANGE = (-1.0, 5.0)

_HTML = """
<div class="draw-trends">
  <div class="bar"><p class="live" aria-live="polite"></p><button type="button" class="undo"></button></div>
  <svg viewBox="0 0 800 360" role="img"></svg>
  <p class="legend"></p>
</div>
"""

_CSS = """
.draw-trends { font-family: var(--st-font, sans-serif); color: var(--st-text-color); }
.draw-trends .bar { display: flex; align-items: center; justify-content: space-between; gap: 1rem; margin: 0 0 .4rem; }
.draw-trends .live { margin: 0; font-size: .9rem; font-variant-numeric: tabular-nums; }
.draw-trends .live b { font-weight: 600; }
.draw-trends .undo { font: inherit; font-size: .85rem; padding: .25rem .7rem; border-radius: 6px; cursor: pointer;
  color: var(--st-text-color); background: var(--st-secondary-background-color);
  border: 1px solid var(--st-border-color, rgba(128,128,128,.3)); }
.draw-trends .undo:disabled { opacity: .45; cursor: default; }
.draw-trends svg { width: 100%; height: auto; display: block; touch-action: none; cursor: crosshair;
  background: var(--st-background-color); border: 1px solid var(--st-border-color, rgba(128,128,128,.3));
  border-radius: 6px; user-select: none; }
.draw-trends .legend { margin: .4rem 0 0; font-size: .85rem; opacity: .85; }
.draw-trends .legend span { margin-right: 1.1rem; white-space: nowrap; display: inline-block; }
.draw-trends .legend i { display: inline-block; width: 1.4rem; height: 0; margin-right: .35rem;
  vertical-align: middle; border-top: 3px solid; }
.draw-trends .legend i.dot { width: .55rem; height: .55rem; border: 0; border-radius: 50%; }
"""

_JS = """
const W = 800, H = 360, L = 48, R = 16, T = 16, B = 36
const STATE = new WeakMap()
const copy = o => JSON.parse(JSON.stringify(o))
const mean = a => a.reduce((s, v) => s + v, 0) / a.length

function el(name, attrs) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name)
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v)
  return node
}

export default function (component) {
  const { data, parentElement, setStateValue } = component
  const svg = parentElement.querySelector("svg")
  const legend = parentElement.querySelector(".legend")
  const live = parentElement.querySelector(".live")
  const undo = parentElement.querySelector(".undo")
  if (!svg || !data) return

  let st = STATE.get(parentElement)
  if (!st) { st = { dragging: false, last: null, history: [], version: null }; STATE.set(parentElement, st) }
  if (!st.dragging) st.curves = copy(data.curves)
  // A new drawing from Python (a preset, "Start again", another number of periods) clears the history.
  if (st.version !== data.version) { st.history = []; st.version = data.version }

  const n = st.curves.control.length, tp = data.treatment_period
  const [ymin, ymax] = data.y_range
  const step = (W - L - R) / (n - 1)
  const x = i => L + i * step
  const y = v => T + (ymax - v) / (ymax - ymin) * (H - T - B)
  const colors = data.colors, labels = data.labels
  const fmt = v => (Math.abs(v) < 0.0005 ? 0 : v).toLocaleString(labels.locale, { minimumFractionDigits: 3, maximumFractionDigits: 3, signDisplay: "always" })

  function path(values, from) {
    let d = ""
    for (let i = from; i < values.length; i++) d += (i === from ? "M" : "L") + x(i).toFixed(1) + "," + y(values[i]).toFixed(1)
    return d
  }

  // Before the treatment period the counterfactual is the treated curve.
  const cfValues = () => st.curves.counterfactual.map((v, i) => (i < tp ? st.curves.treated[i] : v))

  // Same formulas as simulation_engine.drawn_world.expected_did / assumed_counterfactual.
  function numbers() {
    const c = st.curves.control, t = st.curves.treated, cf = cfValues()
    const pre = [...Array(tp).keys()], post = [...Array(n - tp).keys()].map(k => k + tp)
    const gap = mean(pre.map(i => t[i] - c[i]))
    const trueAtt = mean(post.map(i => t[i] - cf[i]))
    const did = mean(post.map(i => t[i])) - mean(pre.map(i => t[i])) - (mean(post.map(i => c[i])) - mean(pre.map(i => c[i])))
    return { assumed: c.map(v => v + gap), trueAtt, did, bias: did - trueAtt }
  }

  function legendItem(color, text, kind) {
    const s = document.createElement("span"), i = document.createElement("i")
    if (kind === "dot") { i.className = "dot"; i.style.background = color } else { i.style.borderTopColor = color }
    if (kind === "dashed" || kind === "dotted") i.style.borderTopStyle = kind
    s.append(i, text); return s
  }

  function draw() {
    svg.replaceChildren()
    const tick = ymax - ymin > 8 ? 2 : 1
    for (let v = Math.ceil(ymin); v <= ymax; v += tick) {
      svg.appendChild(el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "currentColor", "stroke-opacity": 0.12 }))
      const t = el("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end", "font-size": 12, fill: "currentColor", "fill-opacity": 0.7 })
      t.textContent = v; svg.appendChild(t)
    }
    const every = Math.max(1, Math.ceil(n / 15))
    for (let i = 0; i < n; i += every) {
      const t = el("text", { x: x(i), y: H - B + 18, "text-anchor": "middle", "font-size": 12, fill: "currentColor", "fill-opacity": 0.7 })
      t.textContent = i; svg.appendChild(t)
    }
    const xl = el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", "font-size": 12, fill: "currentColor", "fill-opacity": 0.7 })
    xl.textContent = labels.period; svg.appendChild(xl)

    const cf = cfValues(), num = numbers()
    let band = ""
    for (let i = tp; i < n; i++) band += (i === tp ? "M" : "L") + x(i) + "," + y(st.curves.treated[i])
    for (let i = n - 1; i >= tp; i--) band += "L" + x(i) + "," + y(cf[i])
    svg.appendChild(el("path", { d: band + "Z", fill: colors.effect, "fill-opacity": 0.18, stroke: "none" }))

    const xt = x(tp) - step / 2
    svg.appendChild(el("line", { x1: xt, x2: xt, y1: T, y2: H - B, stroke: colors.marker, "stroke-dasharray": "5 4", "stroke-width": 1.5 }))
    const tl = el("text", { x: xt + 6, y: T + 12, "font-size": 12, fill: colors.marker })
    tl.textContent = labels.treatment; svg.appendChild(tl)

    // What DiD assumes the treated group would have done.
    svg.appendChild(el("path", { d: path(num.assumed, Math.max(tp - 1, 0)), fill: "none", stroke: colors.assumed,
      "stroke-width": 2, "stroke-dasharray": "2 4", "stroke-linecap": "round" }))

    if (data.observed) {
      for (const [name, color] of [["control", colors.control], ["treated", colors.treated]]) {
        data.observed[name].forEach((v, i) => {
          if (v >= ymin && v <= ymax) svg.appendChild(el("circle", { cx: x(i), cy: y(v), r: 4, fill: "none", stroke: color, "stroke-width": 1.5 }))
        })
      }
    }

    const lines = [
      ["control", st.curves.control, 0, colors.control, ""],
      ["counterfactual", cf, Math.max(tp - 1, 0), colors.treated, "6 5"],
      ["treated", st.curves.treated, 0, colors.treated, ""],
    ]
    for (const [name, values, from, color, dash] of lines) {
      const active = name === data.active
      svg.appendChild(el("path", { d: path(values, from), fill: "none", stroke: color, "stroke-width": active ? 3.5 : 2.2,
        "stroke-dasharray": dash, "stroke-opacity": active ? 1 : 0.75, "stroke-linejoin": "round" }))
      if (active) {
        for (let i = name === "counterfactual" ? tp : 0; i < n; i++) svg.appendChild(el("circle", { cx: x(i), cy: y(values[i]), r: 3.5, fill: color }))
      }
    }

    const items = [
      legendItem(colors.treated, labels.treated, "solid"),
      legendItem(colors.treated, labels.counterfactual, "dashed"),
      legendItem(colors.control, labels.control, "solid"),
      legendItem(colors.assumed, labels.assumed, "dotted"),
      legendItem(colors.effect, labels.effect, "dot"),
    ]
    if (data.observed) items.push(legendItem(colors.treated, labels.observed, "dot"))
    legend.replaceChildren(...items)

    live.replaceChildren()
    const parts = [[labels.true_att, num.trueAtt], [labels.expected_did, num.did], [labels.bias, num.bias]]
    parts.forEach(([label, value], k) => {
      const b = document.createElement("b"); b.textContent = fmt(value)
      live.append(label + " ", b, k < parts.length - 1 ? "  ·  " : "")
    })
    undo.disabled = st.history.length === 0
  }

  function point(e) {
    const r = svg.getBoundingClientRect()
    const px = (e.clientX - r.left) * W / r.width, py = (e.clientY - r.top) * H / r.height
    const i = Math.min(n - 1, Math.max(0, Math.round((px - L) / step)))
    const v = Math.min(ymax, Math.max(ymin, ymax - (py - T) / (H - T - B) * (ymax - ymin)))
    return [i, Math.round(v * 100) / 100]
  }

  function paint(e) {
    const [i, v] = point(e)
    const values = st.curves[data.active]
    const first = data.active === "counterfactual" ? tp : 0
    const [i0, v0] = st.last ?? [i, v]
    const lo = Math.min(i0, i), hi = Math.max(i0, i)
    for (let k = lo; k <= hi; k++) {
      if (k < first) continue
      values[k] = hi === lo ? v : Math.round((v0 + (v - v0) * (k - i0) / (i - i0)) * 100) / 100
    }
    st.last = [i, v]
    draw()
  }

  svg.onpointerdown = e => {
    st.history.push(copy(st.curves)); if (st.history.length > 30) st.history.shift()
    st.dragging = true; st.last = null; svg.setPointerCapture(e.pointerId); paint(e)
  }
  svg.onpointermove = e => { if (st.dragging) paint(e) }
  svg.onpointerup = svg.onpointercancel = () => {
    if (!st.dragging) return
    st.dragging = false; st.last = null
    setStateValue("curves", { version: data.version, curves: copy(st.curves) })
  }
  undo.textContent = labels.undo
  undo.onclick = () => {
    if (!st.history.length) return
    st.curves = st.history.pop()
    draw()
    setStateValue("curves", { version: data.version, curves: copy(st.curves) })
  }
  svg.setAttribute("aria-label", labels.aria)
  draw()
}
"""


def _component():
    """The component, registered on each use: the registry belongs to the running
    Streamlit runtime, so a registration made once at import is missing from a
    later runtime in the same process (each AppTest starts one). Registering an
    identical definition again changes nothing."""
    return st.components.v2.component("causal_lab_draw_trends", html=_HTML, css=_CSS, js=_JS)


def draw_trends(drawing: Drawing, *, treatment_period: int, active: str, labels: dict, key: str,
                version: int = 0, observed: dict | None = None) -> Drawing:
    """Show the drawing, let the student paint the `active` curve, and return
    the curves as they now stand. `version` changes whenever Python replaces the
    drawing, which clears the undo history; `observed` holds the group means of
    data generated from this drawing ({"control": [...], "treated": [...]})."""
    result = _component()(
        key=key,
        data=dict(curves={name: list(getattr(drawing, name)) for name in CURVES},
                  treatment_period=int(treatment_period), active=active, y_range=list(Y_RANGE), labels=labels,
                  version=int(version), observed=observed,
                  colors=dict(control=style.CATEGORICAL[1], treated=style.CATEGORICAL[0], assumed=style.MUTED,
                              effect=style.TRUTH, marker=style.MARKER)),
        on_curves_change=lambda: None,
    )
    # A stroke counts only if it was made on the drawing of this version: after a
    # preset or a new number of periods, the component's state still holds the
    # last stroke on the previous drawing.
    payload = getattr(result, "curves", None)
    curves = payload.get("curves") if isinstance(payload, dict) and payload.get("version") == int(version) else None
    n = len(drawing.control)
    if isinstance(curves, dict) and all(len(curves.get(name) or []) == n for name in CURVES):
        return Drawing(*(list(map(float, curves[name])) for name in CURVES))
    return drawing
