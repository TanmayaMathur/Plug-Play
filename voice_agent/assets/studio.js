"use strict";
const el = id => document.getElementById(id);
const controls = ["send", "record", "process", "upload", "clear", "reset"];
let token, capabilities, recorder, stream, chunks, clock, recording, retry, inputURL, busy = false;
let progressTimer, cancelRequested = false;
const status = text => { el("status").textContent = text; };
const setOptions = (id, items) => {
  el(id).replaceChildren(...items.map(value => new Option(value, value)));
};
async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", "Bearer " + token);
  const response = await fetch(path, {...options, headers});
  const body = await response.json();
  if (!response.ok) throw Error(body.error?.message || "Request failed.");
  return body;
}
function json(data) {
  return {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)};
}
function config() {
  return Object.fromEntries(["stt", "llm", "model", "tts", "voice", "language"].map(k => [k, el(k).value]));
}
function mode() {
  const {stt, llm, tts} = config();
  const voices = tts === "offline" ? Object.entries(capabilities.offline_voices)
    .filter(([, locale]) => el("language").value === "auto" || locale.split("-")[0] === el("language").value)
    .map(([name]) => name) : (tts === "azure" ? capabilities.voices : []);
  const selected = el("voice").value;
  setOptions("voice", ["auto", ...voices]);
  if (voices.includes(selected)) el("voice").value = selected;
  el("voice").disabled = tts === "tone";
  const names = {mock: "mock", whisper: "local Whisper", openrouter: "live OpenRouter", custom: "configured custom endpoint",
    tone: "simulated tone", azure: "live Azure Speech", offline: "local Windows speech"};
  el("mode").textContent = "STT: " + names[stt] + " · LLM: " + names[llm] + " · Audio: " + names[tts] +
    (tts === "offline" && !voices.length ? " · No installed speech voice for this language." : "");
}
function block(active) {
  busy = active;
  controls.forEach(k => { el(k).disabled = active || !token || recorder?.state === "recording"; });
  el("stop").disabled = !recorder || recorder.state !== "recording";
  el("retry").disabled = active || !retry;
}
async function run(fn, repeat = false) {
  if (busy) return;
  block(true);
  cancelRequested = false;
  status("Processing…");
  if (repeat) {
    el("cancel").hidden = false;
    el("cancel").disabled = false;
    const labels = {starting:"Starting…", preprocess:"Preparing audio…", stt:"Transcribing…",
      llm:"Generating response…", tts:"Synthesizing speech…"};
    progressTimer = setInterval(async () => {
      try {
        const state = await api("/v1/session/progress");
        if (busy && state.stage && !cancelRequested) status(labels[state.stage]);
      } catch (_) { /* The turn response reports any failure. */ }
    }, 2500);
  }
  el("retry").hidden = true;
  retry = null;
  try {
    await fn();
    status(recorder?.state === "recording" ? "Recording…" : "Ready.");
  } catch (err) {
    status(err.message);
    if (repeat && !cancelRequested) {
      retry = fn;
      el("retry").hidden = false;
    }
  } finally {
    clearInterval(progressTimer);
    el("cancel").hidden = true;
    block(false);
  }
}
function showHistory(items) {
  el("history").replaceChildren(...items.map(item => {
    const node = document.createElement("article");
    const who = document.createElement("strong");
    who.textContent = item.role === "user" ? "You" : "Agent";
    node.append(who, document.createTextNode(item.content));
    return node;
  }));
  el("history").scrollTop = el("history").scrollHeight;
}
async function refresh() {
  const state = await api("/v1/session");
  showHistory(state.history);
  el("preview").textContent = state.characters ? state.preview : "No document attached.";
}
function player(id, src) {
  const audio = document.createElement("audio");
  audio.controls = true;
  audio.src = src;
  el(id).replaceChildren(audio);
}
async function showTurn(result) {
  el("timings").textContent = Object.entries(result.timings_ms).map(([k, v]) => k + " " + v + " ms").join(" · ");
  el("output-audio").replaceChildren();
  if (result.audio_b64 && ["audio/wav", "audio/mpeg"].includes(result.audio_type)) {
    player("output-audio", "data:" + result.audio_type + ";base64," + result.audio_b64);
  }
  showHistory(result.history);
}
el("chat").addEventListener("submit", event => {
  event.preventDefault();
  const data = {...config(), text: el("text").value.trim(), speak: el("speak").checked};
  if (!data.text) return status("Enter a message.");
  run(async () => {
    await showTurn(await api("/v1/chat", json(data)));
    el("text").value = "";
  }, true);
});
el("llm").onchange = () => { setOptions("model", capabilities.llm[el("llm").value]); mode(); };
["stt", "tts", "language"].forEach(k => { el(k).onchange = mode; });
function previewAudio(file) {
  if (inputURL) URL.revokeObjectURL(inputURL);
  inputURL = URL.createObjectURL(file);
  player("input-audio", inputURL);
}
el("file").onchange = () => {
  recording = null;
  if (el("file").files[0]) previewAudio(el("file").files[0]);
};
el("record").onclick = () => run(async () => {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) throw Error("Microphone recording is unavailable.");
  stream = await navigator.mediaDevices.getUserMedia({audio: true});
  try {
    recorder = new MediaRecorder(stream);
    recording = null;
    el("file").value = "";
    chunks = [];
    recorder.ondataavailable = event => chunks.push(event.data);
    recorder.onstop = () => {
      clearInterval(clock);
      stream.getTracks().forEach(track => track.stop());
      recording = new Blob(chunks, {type: recorder.mimeType});
      previewAudio(recording);
      block(false);
      status("Recording ready.");
    };
    recorder.start();
  } catch (err) {
    stream.getTracks().forEach(track => track.stop());
    throw err;
  }
  const start = Date.now();
  el("elapsed").value = "0 s";
  clock = setInterval(() => {
    const seconds = Math.floor((Date.now() - start) / 1000);
    el("elapsed").value = seconds + " s";
    if (seconds >= capabilities.max_audio_seconds && recorder.state === "recording") recorder.stop();
  }, 250);
});
el("stop").onclick = () => { if (recorder?.state === "recording") recorder.stop(); };
el("process").onclick = () => {
  const data = recording || el("file").files[0];
  if (!data) return status("Record audio or choose a file.");
  const opts = config();
  run(async () => {
    const body = new FormData();
    body.append("file", data, data.name || "recording.webm");
    body.append("options", JSON.stringify(opts));
    await showTurn(await api("/v1/voice/process", {method: "POST", body}));
  }, true);
};
el("upload").onclick = () => run(async () => {
  const file = el("document").files[0];
  if (!file) throw Error("Choose a document.");
  const body = new FormData();
  body.append("file", file);
  await api("/v1/context/upload", {method: "POST", body});
  await refresh();
});
el("clear").onclick = () => run(async () => {
  await api("/v1/context", {method: "DELETE"});
  el("document").value = "";
  await refresh();
});
el("reset").onclick = () => run(async () => {
  if (recorder?.state === "recording") throw Error("Stop recording before starting a new session.");
  try { await api("/v1/sessions", {method: "DELETE"}); }
  catch (err) { if (!err.message.includes("expired")) throw err; }
  token = (await api("/v1/sessions", {method: "POST"})).token;
  el("output-audio").replaceChildren();
  el("input-audio").replaceChildren();
  if (inputURL) URL.revokeObjectURL(inputURL);
  recording = null;
  ["file", "document", "text", "timings"].forEach(k => {
    if ("value" in el(k)) el(k).value = ""; else el(k).textContent = "";
  });
  await refresh();
});
el("retry").onclick = () => { if (retry) run(retry, true); };
el("cancel").onclick = async () => {
  try {
    const state = await api("/v1/session/cancel", {method:"POST"});
    if (busy && state.cancelling) {
      cancelRequested = true;
      el("cancel").disabled = true;
      status("Cancelling after the current stage…");
    }
  } catch (err) { status(err.message); }
};
run(async () => {
  capabilities = await api("/v1/providers");
  setOptions("stt", capabilities.stt);
  setOptions("llm", Object.keys(capabilities.llm));
  setOptions("model", capabilities.llm.mock);
  setOptions("tts", capabilities.tts);
  if (capabilities.tts.includes("offline")) el("tts").value = "offline";
  if (capabilities.stt.includes("whisper")) el("stt").value = "whisper";
  token = (await api("/v1/sessions", {method: "POST"})).token;
  mode();
  await refresh();
});
