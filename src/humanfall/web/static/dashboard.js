"use strict";

const TITLES = {
  fall_suspected: "Possible fall", fall_confirmed: "Fall confirmed", motionless: "Motionless on the floor",
  distress: "Possible cardiac distress", track_lost: "Lost sight of person", recovered: "Got back up after a fall",
  resolved: "Alert resolved", distress_cleared: "Distress cleared", resting: "Lying down (furniture)",
  lying_floor: "Lying down on the floor", got_up: "Got up",
};
const ALERT_STATES = new Set(["fall_alert", "still_alert"]);

const $ = (id) => document.getElementById(id);
const eventsList = $("events"), noEvents = $("no-events"), showInfo = $("show-info");
let events = [];

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;  // never innerHTML: messages are data
  return node;
}

function eventItem(ev) {
  const li = el("li", ev.level);
  if (ev.snapshot) {
    const img = el("img");
    img.src = "/snapshots/" + encodeURIComponent(ev.snapshot);
    img.alt = `Snapshot of person #${ev.track_id}`;
    img.loading = "lazy";
    li.append(img);
  }
  const body = el("div");
  body.append(el("div", "ev-title", `${TITLES[ev.kind] || ev.kind} - person #${ev.track_id}`));
  const when = new Date(ev.created_at).toLocaleTimeString();
  body.append(el("div", "ev-meta", `${when} · video ${ev.t.toFixed(1)} s · ${ev.level}`));
  body.append(el("div", "ev-msg", ev.message.replace(/\s*\{.*\}\s*$/, "")));  // drop debug evidence dict
  li.append(body);
  return li;
}

function renderEvents() {
  const shown = events.filter((e) => showInfo.checked || e.level !== "info");
  eventsList.replaceChildren(...shown.map(eventItem));
  noEvents.hidden = shown.length > 0;
}

function renderPeople(people) {
  const tbody = $("people");
  if (!people.length) {
    const row = el("tr"), cell = el("td", "muted", "No one in view");
    cell.colSpan = 4;
    row.append(cell);
    tbody.replaceChildren(row);
    return;
  }
  tbody.replaceChildren(...people.map((p) => {
    const tr = el("tr", p.visible ? "" : "lost");
    const state = p.distress ? "distress" : p.state;
    tr.append(el("td", "", `#${p.id}`), el("td", `state state-${state}`, state.replaceAll("_", " ")),
              el("td", "", p.posture + (p.surface ? ` (${p.surface})` : "")), el("td", "", p.action || "-"));
    return tr;
  }));
}

function renderBanner(people) {
  const active = people.filter((p) => ALERT_STATES.has(p.state) || p.distress)
    .map((p) => `#${p.id} ${p.distress ? "possible cardiac distress" : p.state === "fall_alert" ? "fall" : "motionless on floor"}`);
  const banner = $("banner");
  banner.hidden = active.length === 0;
  banner.textContent = active.length ? "ALERT - check now: " + active.join(", ") : "";
  document.title = active.length ? `(!) ALERT - HumanFall` : "HumanFall monitor";
  return active.length > 0;
}

function renderStatus(s) {
  const alerting = renderBanner(s.people || []);
  const pill = $("status-pill");
  const label = alerting ? "alert" : s.status;
  pill.textContent = label;
  pill.className = `pill pill-${label}`;
  $("status-msg").textContent = s.message;
  $("fps").textContent = s.status === "monitoring" ? `${s.fps} FPS` : "";
  renderPeople(s.people || []);
}

async function load() {
  const [st, ev] = await Promise.all([fetch("/api/status"), fetch("/api/events")]);
  renderStatus(await st.json());
  events = (await ev.json()).events;
  renderEvents();
}

function connect() {
  const source = new EventSource("/api/stream");
  source.addEventListener("status", (e) => renderStatus(JSON.parse(e.data)));
  source.addEventListener("event", (e) => {
    events.unshift(JSON.parse(e.data));
    events = events.slice(0, 200);
    renderEvents();
  });
  source.addEventListener("cleared", () => { events = []; renderEvents(); });
  // EventSource reconnects by itself; reload the log after a reconnect so nothing is missed.
  source.addEventListener("open", () => load().catch(console.error));
}

showInfo.addEventListener("change", renderEvents);
$("clear").addEventListener("click", async () => {
  await fetch("/api/events", { method: "DELETE" });
});
connect();
