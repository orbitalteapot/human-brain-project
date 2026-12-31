// A video call with the being, through the house's tablet (world/video_call.py, docs/calls.md).
//
// The browser's camera and microphone (getUserMedia) are sent to the house over the world's own
// WebSocket: a picture five times a second (a JPEG, at most 640 pixels a side) and the voice
// (16 kHz mono PCM), live. The house sends back what the being's eyes see (b"V" + a JPEG), its
// voice (b"A" + the rate + PCM16) and the words it said near the tablet. Nothing is recorded,
// here or there. "Be told when it rings" listens for the tablet's rings (answer or decline).
"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const FPS = 5, SIDE = 640, QUALITY = 0.72, RATE = 16000, MAX_FRAME = 230 * 1024;
  let ws = null, media = null, timer = null, mic = null, pending = [], sending = false;
  let listener = null, speaker = null, playAt = 0, eyes = "";

  function say(text, kind) {
    const el = $("status");
    el.textContent = text;
    el.className = kind || "";
  }

  function socket() {
    const out = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
    out.binaryType = "arraybuffer";
    return out;
  }

  function who() {
    return {name: $("name").value.trim(), token: $("token").value};
  }

  function send(bytes, tag) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const out = new Uint8Array(bytes.byteLength + 1);
    out[0] = tag.charCodeAt(0);
    out.set(new Uint8Array(bytes), 1);
    ws.send(out);
  }

  // A picture of the camera, at most SIDE a side, as a JPEG (smaller again if too large).
  function picture(video, canvas) {
    if (!video.videoWidth || sending || (ws && ws.bufferedAmount > 1 << 20)) return;
    const scale = Math.min(1, SIDE / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(2, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(2, Math.round(video.videoHeight * scale));
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    sending = true;
    const encode = quality => canvas.toBlob(blob => {
      if (!blob) { sending = false; return; }
      if (blob.size > MAX_FRAME && quality > 0.3) { encode(quality - 0.2); return; }
      blob.arrayBuffer().then(buffer => { send(buffer, "F"); sending = false; });
    }, "image/jpeg", quality);
    encode(QUALITY);
  }

  // The microphone, as 16 kHz mono PCM16, sent a fifth of a second at a time (not played here).
  function listen(stream) {
    const context = new AudioContext({sampleRate: RATE});
    const source = context.createMediaStreamSource(stream);
    const node = context.createScriptProcessor(4096, 1, 1);
    const silent = context.createGain();
    silent.gain.value = 0;
    node.onaudioprocess = event => {
      const input = event.inputBuffer.getChannelData(0);
      const step = event.inputBuffer.sampleRate / RATE;
      for (let i = 0; i < input.length / step; i++) {
        const v = Math.max(-1, Math.min(1, input[Math.floor(i * step)]));
        pending.push(v < 0 ? v * 32768 : v * 32767);
      }
      while (pending.length >= RATE / FPS) send(Int16Array.from(pending.splice(0, RATE / FPS)).buffer, "A");
    };
    source.connect(node);
    node.connect(silent);
    silent.connect(context.destination);
    return context;
  }

  // The being's voice: b"A" + its rate (uint32 little-endian) + PCM16 mono, played in turn.
  function play(buffer) {
    if (buffer.byteLength < 7) return;
    const rate = new DataView(buffer, 1, 4).getUint32(0, true);
    const pcm = new Int16Array(buffer.slice(5, 5 + Math.floor((buffer.byteLength - 5) / 2) * 2));
    if (!pcm.length || rate < 8000 || rate > 48000) return;
    if (!speaker) speaker = new AudioContext();
    const sound = speaker.createBuffer(1, pcm.length, rate);
    const channel = sound.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 32768;
    const source = speaker.createBufferSource();
    source.buffer = sound;
    source.connect(speaker.destination);
    playAt = Math.max(playAt, speaker.currentTime);
    source.start(playAt);
    playAt += sound.duration;
  }

  // What the being's eyes see: b"V" + a JPEG, shown in place of the last (and let go).
  function see(buffer) {
    const url = URL.createObjectURL(new Blob([buffer.slice(1)], {type: "image/jpeg"}));
    $("eyes").src = url;
    if (eyes) URL.revokeObjectURL(eyes);
    eyes = url;
  }

  function heard(text) {
    const line = document.createElement("div");
    line.textContent = "It said: " + text;
    $("said").appendChild(line);
    while ($("said").childNodes.length > 30) $("said").removeChild($("said").firstChild);
    $("said").scrollTop = $("said").scrollHeight;
  }

  function ringing(ring) {
    $("ring").className = ring ? "on" : "";
    if (ring) $("ring-text").textContent = `${ring.by} is ringing you from the house's tablet.`;
  }

  async function start(op) {
    const me = who();
    if (!me.token) { say("Your join token, please: only the owner and people with one can call.", "bad"); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      say("This browser cannot use your camera from this address. Open the page over https (the door), " +
          "or on the house's own PC as http://localhost.", "bad");
      return;
    }
    hangup(true);
    try {
      media = await navigator.mediaDevices.getUserMedia({
        video: {width: {ideal: 640}, height: {ideal: 480}, frameRate: {ideal: FPS}},
        audio: {echoCancellation: true, noiseSuppression: true, channelCount: 1},
      });
    } catch (error) {
      say("No call: " + (error && error.message ? error.message : "the browser said no"), "bad");
      return;
    }
    const video = $("me");
    video.srcObject = media;
    video.play().catch(() => {});
    const canvas = document.createElement("canvas");
    ws = socket();
    ws.onopen = () => ws.send(JSON.stringify({type: "call", op, name: me.name, token: me.token, rate: RATE}));
    ws.onmessage = event => {
      if (typeof event.data !== "string") {
        const tag = new Uint8Array(event.data, 0, 1)[0];
        if (tag === 86) see(event.data);          // "V"
        else if (tag === 65) play(event.data);    // "A"
        return;
      }
      let m;
      try { m = JSON.parse(event.data); } catch (e) { return; }
      if (m.type !== "call" && m.type !== "error") return;
      if (m.ok && m.calling) {
        say(`On a call with the being, as ${m.calling}.`, "on");
        ringing(null);
        $("hangup").disabled = false;
        timer = setInterval(() => picture(video, canvas), 1000 / FPS);
        mic = listen(media);
      } else if (m.said) {
        heard(m.said);
      } else if (m.ended) {
        hangup(true);
        say(m.ended.why === "hung_up" ? "The being hung up (it touched the tablet)." : "The call ended.", "");
      } else if (m.ok === false || m.type === "error") {
        say("The house said: " + (m.error || "no"), "bad");
        if (!timer) hangup(true);
      }
    };
    ws.onclose = () => { if (media) { hangup(true); say("The connection to the house closed: the call ended.", ""); } };
  }

  function hangup(quiet) {
    if (timer) { clearInterval(timer); timer = null; }
    if (mic) { mic.close().catch(() => {}); mic = null; }
    pending = [];
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({type: "call", op: "stop"}));
    if (ws) { const old = ws; ws = null; setTimeout(() => old.close(), 300); }
    if (media) { for (const track of media.getTracks()) track.stop(); media = null; }
    $("me").srcObject = null;
    $("hangup").disabled = true;
    if (!quiet) say("Not on a call.", "");
  }

  // Told when the being rings: a connection of its own, with the token, until the page closes.
  function waitForRings() {
    const me = who();
    if (!me.token) { say("Your join token, please.", "bad"); return; }
    if (listener) listener.close();
    listener = socket();
    listener.onopen = () => listener.send(JSON.stringify({type: "call", op: "listen", name: me.name, token: me.token}));
    listener.onmessage = event => {
      let m;
      try { m = JSON.parse(event.data); } catch (e) { return; }
      if (m.type !== "call") return;
      if (m.listening) { say(`You will be told here when it rings (${m.listening}).`, ""); ringing(m.ringing); }
      else if ("ring" in m) ringing(m.ring);
      else if (m.ok === false) say("The house said: " + (m.error || "no"), "bad");
    };
  }

  // Declined on the listening connection, or on one of its own (opened from the console's notice).
  function decline() {
    const me = who();
    if (!me.token) { say("Your join token, please.", "bad"); return; }
    const tell = out => out.send(JSON.stringify({type: "call", op: "decline", name: me.name, token: me.token}));
    if (listener && listener.readyState === WebSocket.OPEN) tell(listener);
    else { const once = socket(); once.onopen = () => { tell(once); setTimeout(() => once.close(), 500); }; }
    ringing(null);
  }

  $("call").onclick = () => start("start");
  $("answer").onclick = () => start("answer");
  $("decline").onclick = decline;
  $("hangup").onclick = () => hangup();
  $("listen").onclick = waitForRings;
  window.addEventListener("pagehide", () => { hangup(true); if (listener) listener.close(); });
  // Opened from the console's "it is ringing" notice: Answer and Decline are shown at once (your
  // token first; a ring that has ended is answered "the tablet is not ringing").
  if (location.hash === "#answer") $("ring").className = "on";
})();
