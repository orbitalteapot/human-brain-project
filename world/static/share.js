// Sharing a screen to the house's television (world/screen_share.py, docs/films.md).
//
// The browser captures this tab (or another tab or window the owner picks) with its own
// screen capture (getDisplayMedia), and sends the house a picture five times a second (a
// JPEG, at most 640 pixels a side) and its sound (16 kHz mono PCM), live, over the world's
// own WebSocket. Nothing is recorded here or there. YouTube plays in its own embedded player
// on this page, in the owner's browser: the house never fetches anything from YouTube.
"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const FPS = 5, SIDE = 640, QUALITY = 0.72, RATE = 16000, MAX_FRAME = 230 * 1024;
  let ws = null, stream = null, timer = null, audio = null, pending = [], sending = false;

  function say(text, kind) {
    const el = $("status");
    el.textContent = text;
    el.className = kind || "off";
  }

  // A YouTube link (watch, youtu.be, shorts, embed, live) or a bare video id -> the id, or "".
  function videoId(text) {
    const value = (text || "").trim();
    if (/^[A-Za-z0-9_-]{11}$/.test(value)) return value;
    let url;
    try { url = new URL(value); } catch (e) { return ""; }
    const host = url.hostname.replace(/^www\.|^m\.|^music\./, "");
    let id = "";
    if (host === "youtu.be") id = url.pathname.slice(1).split("/")[0];
    else if (host === "youtube.com" || host === "youtube-nocookie.com") {
      id = url.searchParams.get("v") || "";
      const parts = url.pathname.split("/").filter(Boolean);
      if (!id && ["shorts", "embed", "live", "v"].includes(parts[0])) id = parts[1] || "";
    }
    return /^[A-Za-z0-9_-]{11}$/.test(id) ? id : "";
  }

  $("play").onclick = () => {
    const id = videoId($("link").value);
    if (!id) { say("That is not a YouTube link or video id.", "bad"); return; }
    const player = $("player");
    player.src = `https://www.youtube-nocookie.com/embed/${id}?autoplay=1&rel=0&playsinline=1`;
    player.style.display = "block";
  };

  function send(bytes, tag) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const out = new Uint8Array(bytes.byteLength + 1);
    out[0] = tag.charCodeAt(0);
    out.set(new Uint8Array(bytes), 1);
    ws.send(out);
  }

  // A picture of the shared screen, at most SIDE a side, as a JPEG (smaller again if too large).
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

  // The shared sound, as 16 kHz mono PCM16, sent a fifth of a second at a time.
  function listen(media) {
    if (!media.getAudioTracks().length) return null;
    const context = new AudioContext({sampleRate: RATE});
    const source = context.createMediaStreamSource(media);
    const node = context.createScriptProcessor(4096, 1, 1);
    const silent = context.createGain();
    silent.gain.value = 0;                   // the tab is heard here already: not twice
    node.onaudioprocess = event => {
      const input = event.inputBuffer.getChannelData(0);
      const rate = event.inputBuffer.sampleRate;
      const step = rate / RATE;
      for (let i = 0; i < input.length / step; i++) {
        const v = Math.max(-1, Math.min(1, input[Math.floor(i * step)]));
        pending.push(v < 0 ? v * 32768 : v * 32767);
      }
      while (pending.length >= RATE / FPS) {
        const piece = Int16Array.from(pending.splice(0, RATE / FPS));
        send(piece.buffer, "A");
      }
    };
    source.connect(node);
    node.connect(silent);
    silent.connect(context.destination);
    return context;
  }

  async function start(thisTab) {
    const name = $("name").value.trim(), token = $("token").value;
    if (!token) { say("Your join token, please: only the owner and people with one can share.", "bad"); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      say("This browser cannot share a screen from this address. Open the page over https (the door), " +
          "or on the house's own PC as http://localhost.", "bad");
      return;
    }
    stop(true);
    try {
      stream = await navigator.mediaDevices.getDisplayMedia({
        video: {frameRate: FPS, width: {max: 1280}, height: {max: 1280}},
        audio: true,
        preferCurrentTab: !!thisTab,
        selfBrowserSurface: thisTab ? "include" : "exclude",
        surfaceSwitching: "include",
        systemAudio: "exclude",
      });
    } catch (error) {
      say("Not shared: " + (error && error.message ? error.message : "the browser said no"), "bad");
      return;
    }
    const video = $("preview");
    video.srcObject = stream;
    video.style.display = "block";
    video.play().catch(() => {});
    const canvas = document.createElement("canvas");
    ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
    ws.binaryType = "arraybuffer";
    ws.onopen = () => ws.send(JSON.stringify({type: "share", op: "start", name, token, rate: RATE}));
    ws.onmessage = event => {
      if (typeof event.data !== "string") return;
      let m;
      try { m = JSON.parse(event.data); } catch (e) { return; }
      if (m.type === "share" && m.ok && m.sharing) {
        say(`Sharing to the television as ${m.sharing}.`, "on");
        $("stop").disabled = false;
        timer = setInterval(() => picture(video, canvas), 1000 / FPS);
        audio = listen(stream);
      } else if (m.type === "share" && m.ended) {
        say("Not sharing.", "off");
      } else if ((m.type === "share" && m.ok === false) || m.type === "error") {
        say("The house said: " + (m.error || "no"), "bad");
        if (!timer) stop(true);
      }
    };
    ws.onclose = () => { if (stream) { stop(true); say("The connection to the house closed: not sharing.", "off"); } };
    for (const track of stream.getTracks()) track.onended = () => stop();
  }

  function stop(quiet) {
    if (timer) { clearInterval(timer); timer = null; }
    if (audio) { audio.close().catch(() => {}); audio = null; }
    pending = [];
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({type: "share", op: "stop"}));
    if (ws) { const old = ws; ws = null; setTimeout(() => old.close(), 300); }
    if (stream) { for (const track of stream.getTracks()) track.stop(); stream = null; }
    $("preview").style.display = "none";
    $("stop").disabled = true;
    if (!quiet) say("Not sharing.", "off");
  }

  $("share-tab").onclick = () => start(true);
  $("share-any").onclick = () => start(false);
  $("stop").onclick = () => stop();
  window.addEventListener("pagehide", () => stop(true));
})();
