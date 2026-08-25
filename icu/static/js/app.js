const fallenMessagesList = document.querySelector("#fallen-messages-list");
const realTimeAlertsList = document.querySelector("#real-time-alerts-list");
const noFallsMessage = document.querySelector("#no-falls-message");
const cameraFeed = document.querySelector("#intro-image");

function formatMessage(alert) {
    const fallDetected = alert.kind === "fall";
    const heartDistress = alert.kind === "distress";
    return `Fall Detected: ${fallDetected}, Heart Distress: ${heartDistress}`;
}

function appendMessage(list, text, prepend = false) {
    const item = document.createElement("li");
    item.textContent = text;
    if (prepend) {
        list.prepend(item);
    } else {
        list.append(item);
    }
}

function renderFallenMessages(alerts) {
    fallenMessagesList.replaceChildren();
    noFallsMessage.hidden = alerts.length > 0;
    alerts.forEach((alert) => appendMessage(fallenMessagesList, formatMessage(alert)));
}

function handleAlert(alert) {
    noFallsMessage.hidden = true;
    appendMessage(fallenMessagesList, formatMessage(alert), true);

    const prefix = alert.kind === "fall" ? "Fall Alert" : "Heart Distress Alert";
    appendMessage(realTimeAlertsList, `${prefix}: ${alert.message}`, true);
}

async function loadMessages() {
    const response = await fetch("/api/alerts");
    if (!response.ok) throw new Error("Could not load alert history");
    const data = await response.json();
    renderFallenMessages(data.alerts);
}

function connectLiveAlerts() {
    const events = new EventSource("/api/events");
    events.addEventListener("alert", (event) => handleAlert(JSON.parse(event.data)));
    events.addEventListener("alerts_cleared", () => renderFallenMessages([]));
}

function recordVoice() {
    window.alert("Recording voice...");
}

function openCamera() {
    cameraFeed.src = `/video_feed?refresh=${Date.now()}`;
    window.alert("Opening camera...");
}

loadMessages().catch(() => {});
connectLiveAlerts();
