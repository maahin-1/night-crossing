"use strict";

const byId = (id) => document.getElementById(id);
const canvas = byId("deck");
const ctx = canvas.getContext("2d");
const backdrop = document.createElement("canvas");
backdrop.width = canvas.width;
backdrop.height = canvas.height;
const paint = backdrop.getContext("2d");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const areas = {
  cabin_a: { label: "Port cabins", x: 113, y: 102 },
  cabin_b: { label: "Starboard cabins", x: 113, y: 174 },
  transit_1: { label: "Passage", x: 190, y: 139 },
  assembly_1: { label: "Assembly", x: 279, y: 139 },
  rescue_1: { label: "Lifeboat station", x: 365, y: 139 },
};
const coats = ["#c98b59", "#b65f56", "#6d9393", "#8e87a5", "#b8a16c", "#687c9d", "#d6b781", "#83966c"];
const routeLabels = [[82,76,"PORT CABINS"],[71,202,"STARBOARD CABINS"],[169,122,"PASSAGE"],[256,116,"ASSEMBLY"],[342,116,"LIFEBOATS"]];
const lanterns = [[148,99],[148,179],[229,132],[326,132],[399,130]];
const actionGlyphs = {
  MOVE: ["00100", "00010", "11111", "00010", "00100"],
  FOLLOW: ["01010", "00101", "11111", "00101", "01010"],
  REUNITE: ["01010", "11111", "11111", "01110", "00100"],
  HELP: ["00100", "00100", "11111", "00100", "00100"],
  WAIT: ["11111", "01010", "00100", "01010", "11111"],
  BOARD: ["00100", "01110", "10101", "00100", "01110"],
  CONFRONT: ["00100", "00100", "00100", "00000", "00100"],
  QUEUE: ["11111", "00000", "11110", "00000", "11100"],
  SAFE: ["00001", "00010", "10100", "11000", "00000"],
};

function rect(g, color, x, y, w, h) {
  g.fillStyle = color;
  g.fillRect(Math.round(x), Math.round(y), w, h);
}

function shape(g, color, points) {
  g.beginPath();
  g.moveTo(...points[0]);
  for (const point of points.slice(1)) g.lineTo(...point);
  g.closePath();
  g.fillStyle = color;
  g.fill();
}

function room(x, y, w, h, doorY) {
  rect(paint, "#3e3932", x, y, w, h);
  for (let p = y + 4; p < y + h; p += 5) rect(paint, "#514339", x + 1, p, w - 3, 1);
  rect(paint, "#303239", x - 1, y - 1, w + 1, 3);
  rect(paint, "#ab9270", x - 1, y - 3, w + 1, 2);
  rect(paint, "#ae9476", x - 2, y, 2, h);
  rect(paint, "#9b846c", x - 1, y + h, w + 2, 2);
  rect(paint, "#9b846c", x + w - 1, y, 2, doorY - y);
  rect(paint, "#9b846c", x + w - 1, doorY + 14, 2, y + h - doorY - 14);
}

function bunk(x, y) {
  rect(paint, "#26272c", x, y + 2, 17, 10);
  rect(paint, "#786c63", x, y, 16, 9);
  rect(paint, "#b2a28d", x + 2, y + 2, 4, 5);
  rect(paint, "#52686a", x + 7, y + 2, 7, 5);
}

function crate(x, y) {
  rect(paint, "#302923", x + 1, y + 1, 10, 10);
  rect(paint, "#957451", x, y, 9, 9);
  rect(paint, "#674d38", x + 2, y + 2, 5, 5);
  rect(paint, "#b48f60", x, y, 9, 1);
}

function boat(x, y) {
  shape(paint, "#272925", [[x-24,y],[x-19,y-7],[x+16,y-7],[x+24,y],[x+16,y+7],[x-19,y+7]]);
  shape(paint, "#c3a578", [[x-23,y-1],[x-18,y-6],[x+15,y-6],[x+22,y-1],[x+15,y+5],[x-18,y+5]]);
  rect(paint, "#735840", x-15,y-4,29,8);
  for(let i=-12;i<=12;i+=8) rect(paint,"#9a7954",x+i,y-4,2,8);
  rect(paint,"#e2c594",x-14,y-6,28,1);
}

function drawBackdrop() {
  rect(paint, "#081827", 0, 0, 480, 270);
  for (let y = 0; y < 270; y += 2) rect(paint, y % 6 === 0 ? "#102539" : "#0c2032", 0, y, 480, 1);
  for (let i = 0; i < 300; i++) {
    const x = (i * 113 + i * i * 7) % 480;
    const y = (i * 71 + i * i * 3) % 270;
    rect(paint, i % 11 ? "#183448" : "#274a60", x, y, 2 + i % 8, 1);
  }
  const hull = [[45,88],[59,66],[87,51],[345,51],[389,58],[420,75],[464,135],[420,195],[389,212],[345,219],[87,219],[59,204],[45,182]];
  shape(paint,"#071923",hull.map(([x,y])=>[x-6,y+5]));
  shape(paint,"#213445",hull.map(([x,y])=>[x,y+6]));
  shape(paint,"#80674b",hull);
  const deck = [[49,90],[62,69],[88,54],[344,54],[386,61],[417,78],[459,135],[417,192],[386,209],[344,216],[88,216],[62,201],[49,180]];
  paint.save();
  shape(paint,"#685047",deck);
  paint.clip();
  for (let y = 54; y < 216; y += 5) {
    rect(paint, "#493c39", 48, y, 412, 1);
    for (let x = 50 + y % 23; x < 459; x += 26) {
      rect(paint,"#785c4c",x,y+1,20,1);
      rect(paint,"#4a3937",x+22,y+1,1,4);
      rect(paint,"#75584b",x+4,y+3,6,1);
    }
  }
  rect(paint,"#4d4141",47,130,412,20);
  for(let x=150;x<400;x+=12) rect(paint,"#a28260",x,140,5,1);
  rect(paint,"#775c4b",49,130,408,1);
  rect(paint,"#382f33",49,150,408,1);
  paint.restore();
  rect(paint, "#bdad8e", 89, 54, 254, 2);
  rect(paint, "#a2957e", 89, 213, 254, 2);
  for(let x=93;x<353;x+=18){rect(paint,"#ddc59a",x,53,2,4);rect(paint,"#d2b48e",x,212,2,4);}
  for(let x=96;x<334;x+=15){rect(paint,"#152936",x,218,5,3);rect(paint,"#d39357",x+1,219,3,1);}
  room(73,84,73,39,98);
  room(73,155,73,38,164);
  for (const y of [88, 110, 158, 181]) { bunk(79,y); bunk(122,y); }
  rect(paint,"#868278",153,127,66,1);
  rect(paint,"#868278",153,153,66,1);
  for (let y=91;y<187;y+=9) { rect(paint,"#473f3a",224,y,2,5); rect(paint,"#8c7968",225,y,1,3); }
  rect(paint,"#766452",245,121,70,38);
  for(let x=246;x<314;x+=6) rect(paint,"#6d5b4d",x,122,1,36);
  rect(paint,"#b19a77",246,121,68,1);
  rect(paint,"#b19a77",246,158,68,1);
  crate(248,87);crate(260,89);crate(298,173);crate(307,176);
  for(const y of [86,96,174,184]) {rect(paint,"#353c3a",330,y,68,2);rect(paint,"#82918a",337,y-2,2,5);rect(paint,"#82918a",387,y-2,2,5);}
  boat(364,89);boat(364,184);
  rect(paint,"#333e3e",414,123,9,25);rect(paint,"#9b9a84",415,128,7,13);
  for(const y of [106,155]) {
    rect(paint,"#30292a",408,y,18,12);
    rect(paint,"#7b7362",410,y-2,15,11);
    for(let row=0;row<4;row++) rect(paint,"#3c403d",412,y+row*2,11,1);
  }
  for(const [x,y] of lanterns) {
    rect(paint,"#825c44",x-6,y-5,12,10);
    rect(paint,"#9a704b",x-4,y-4,8,8);
    rect(paint,"#6e5842",x-3,y-3,8,8);rect(paint,"#bf9158",x-1,y-1,4,4);rect(paint,"#ffe3a0",x,y,2,2);
  }
  paint.font = "7px monospace";
  for (const [x,y,label] of routeLabels) {
    const width = Math.ceil(paint.measureText(label).width) + 6;
    rect(paint,"#25272c",x-3,y-8,width,11);
    rect(paint,"#a57c50",x-3,y-8,width,1);
    paint.fillStyle="#fde1ac";paint.fillText(label,x,y);
  }
}

drawBackdrop();

let replay = null;
let index = 0;
let selected = "g_00";
let playing = false;
let clock = 0;
let lastFrameAt = null;
let lastPaintAt = -Infinity;
let recentEvents = [];
let sprites = [];
let loading = false;
let advancing = false;

const profileNames = ["balanced_responder", "family_protector", "cooperative_leader", "authority_follower",
  "crowd_follower", "hesitant_responder", "self_preserver", "ruthless_self_preserver",
  "opportunistic_rule_breaker", "threat_reactive_aggressor"];
const names = ["Rowan", "Elena", "Maren", "Julian", "Tessa", "Darius", "Sora", "Nolan"];
const roster = [];

function updateSetup() {
  const population = byId("population");
  if (!population.validity.valid) return;
  const count = Number(population.value);
  const boatSeats = byId("seats");
  boatSeats.max = count - 1;
  if (Number(boatSeats.value) >= count) boatSeats.value = count - 1;
  const deadline = byId("deadline");
  deadline.min = byId("live-scenario").value === "delayed_boarding" ? 15 : 6;
  if (Number(deadline.value) < Number(deadline.min)) deadline.value = deadline.min;

  while (roster.length < count) {
    const i = roster.length;
    const label = document.createElement("label");
    const select = document.createElement("select");
    select.replaceChildren(...profileNames.map((p) => new Option(display(p), p)));
    select.value = profileNames[i === 7 ? 0 : i % profileNames.length];
    label.append(names[i] || `Passenger ${i + 1}`, select);
    byId("roster").append(label);
    roster.push(select);
  }
  roster.forEach((select, i) => { select.parentElement.hidden = i >= count; });
}

function display(text) {
  return typeof text === "string" && text ? text.replaceAll("_", " ") : "—";
}

function describeResolution(resolution, frame) {
  if (!resolution) return "—";
  const [kind, detail] = resolution.split(":");
  const target = detail?.split("->").at(-1);
  const area = areas[target]?.label;
  const person = frame.agents.find((agent)=>agent.id===target)?.name;
  if (kind === "moved" && area) return `Moved to ${area}`;
  if (kind === "move_congested" && area) return `Queued for ${area}`;
  if (kind === "helped" && person) return `Helped ${person}`;
  if (kind === "boarded") return "Boarded a lifeboat";
  if (kind === "board_denied_full") return "Lifeboat full";
  if (kind === "board_no_open_pool") return "Boarding closed";
  if (kind === "hazard_exposure") return "Exposure limit reached";
  if (kind === "wait") return "Waited";
  if (kind === "horizon") return replay?.session_id ? "Still aboard at sinking" : "Time ran out";
  return display(resolution);
}

function position(agent) {
  const slot = Math.max(0, Number(agent.id.split("_").at(-1)) || 0);
  if (replay.frames[0].agents.length > 8) {
    if (agent.status === "safe") return { x: 344 + (slot % 8) * 6, y: slot < 8 ? 89 : 184 };
    const a = areas[agent.node] || areas.transit_1;
    return { x: a.x + (slot % 4 - 1.5) * 9, y: a.y + (Math.floor(slot / 4) - 1.5) * 9 };
  }
  if (agent.status === "safe") return { x: 347 + (slot % 4) * 9, y: slot < 4 ? 89 : 184 };
  const a = areas[agent.node] || areas.transit_1;
  return { x: a.x + (slot % 4 - 1.5) * 8, y: a.y + (Math.floor(slot / 4) - 0.5) * 13 };
}

function passenger(g, agent, x, y, time, isMoving) {
  const slot = Number(agent.id.split("_").at(-1)) || 0;
  const stride = isMoving && Math.floor(time / 105) % 2 ? 1 : 0;
  const safe = agent.status === "safe";
  const active = agent.status === "active";
  const coat = safe ? "#72ad9f" : active ? coats[slot % coats.length] : "#677477";
  rect(g, "#28252a", x-5, y+4, 11, 2);
  if (agent.id === selected) {
    const gold = "#ffd17c";
    for (const [dx,dy,side] of [[-7,-9,1],[7,-9,-1],[-7,7,1],[7,7,-1]]) {
      rect(g,gold,x+dx+Math.min(0,side*3),y+dy,4,1);
      rect(g,gold,x+dx,y+dy+(dy<0 ? 0 : -3),1,4);
    }
  }
  rect(g,"#252b32",x-2,y+2,2,4-stride);rect(g,"#252b32",x+1,y+2,2,3+stride);
  rect(g,"#352d32",x-4,y-3,9,7);
  rect(g,coat,x-3,y-3,7,6);
  rect(g,"#aa9280",x,y-2,1,4);
  rect(g,"#4d3a38",x-3,y-8,7,6);
  rect(g,["#edc6a0","#c89873","#d9aa82","#a67862"][slot % 4],x-2,y-7,5,5);
  rect(g,slot%2 ? "#664132" : "#3e332e",x-3,y-8,7,2);
  rect(g,"#442d2c",x+1,y-5,1,1);
  if (slot % 3 === 0) rect(g,"#c2ad83",x-4,y-8,9,1);
  if (safe) rect(g,"#b7e6cf",x+4,y-8,2,2);
}

function seaAndLanterns(time) {
  const flow = Math.floor(time / 190) % 16;
  for (let i = 0; i < 34; i++) {
    const x = (i * 71 + flow + i * i * 3) % 470;
    const y = i < 17 ? (i * 19) % 31 + 16 : 231 + (i * 23) % 24;
    rect(ctx,i % 7 ? "#274a60" : "#3e6572",x,y,4+i%9,1);
    if (i % 4 === 0) rect(ctx,"#163347",x+3,y+2,4+i%5,1);
  }
  for (const [x,y] of lanterns) {
    if ((Math.floor(time / 230) + x) % 9 < 2) {
      rect(ctx,"#dcb070",x,y,2,2);
    } else {
      rect(ctx,"#ffe8ac",x,y,2,2);
      rect(ctx,"#c79960",x-3,y+1,2,1);
    }
  }
}

function passengerAction(agent) {
  if (agent.status === "safe") return "SAFE";
  if (agent.status !== "active") return null;
  if (/^(move_congested|board_denied_full|board_no_open_pool)/.test(agent.resolution || "")) return "QUEUE";
  return actionGlyphs[agent.action] ? agent.action : null;
}

function drawMarkers(clock, period) {
  const showNames = byId("name-tags")?.checked;
  const showActions = byId("action-markers")?.checked;
  const markerColor = { SAFE: "#8ee2bd", HELP: "#96dcbf", WAIT: "#d5c299", QUEUE: "#ffe0a0", REUNITE: "#f2a4ae" };
  const occupied = [];
  ctx.font = "bold 7px monospace";
  // The selected passenger gets first choice of label position in a crowded passage.
  const order = [...sprites].sort((a,b)=>Number(b.agent.id===selected)-Number(a.agent.id===selected));
  for (const sprite of order) {
    const {agent, x, y} = sprite;
    const focused = agent.id === selected;
    if (agent.status === "not_safe" && !focused) continue;
    const action = showActions && (!playing || clock < period * .83) ? passengerAction(agent) : null;
    const name = focused || showNames ? agent.name.replace(/^Passenger /,"P").split(" ")[0] : "";
    if (!action && !name) continue;
    const textWidth = name ? Math.ceil(ctx.measureText(name).width) + 4 : 0;
    const width = textWidth + (action ? 9 : 0);
    let bounds;
    for (const offset of [0, -10, 25]) {
      const left = Math.min(canvas.width - width - 2, Math.max(2, Math.round(x - width / 2)));
      const top = Math.round(y - 20 + offset);
      if (!occupied.some(([bx,by,bw])=>left<bx+bw+1&&left+width+1>bx&&top<by+11&&top+11>by)) {
        bounds = [left,top,width];
        break;
      }
    }
    if (!bounds) continue;
    occupied.push(bounds);
    const [left,top] = bounds;
    rect(ctx,focused ? "#f4bf74" : "#594647",left,top,width,10);
    rect(ctx,"#172431",left+1,top+1,width-2,8);
    if (action) {
      const color = markerColor[action] || "#b2d8f2";
      for (const [dy,row] of actionGlyphs[action].entries()) {
        for (let dx=0;dx<5;dx++) if (row[dx] === "1") rect(ctx,color,left+2+dx,top+2+dy,1,1);
      }
    }
    if (name) {
      ctx.fillStyle = focused ? "#fff1cc" : "#e1ded1";
      ctx.fillText(name,left+(action ? 9 : 2),top+7);
    }
  }
}

function draw(now) {
  const ms = lastFrameAt === null ? 0 : Math.min(now - lastFrameAt, 100);
  lastFrameAt = now;
  const period = (replay?.session_id ? 1000 : 550) / Number(byId("speed").value);
  if (playing && replay) {
    clock += ms;
    if (clock >= period) {
      if (index < replay.frames.length - 1) {
        index += 1;
        clock = 0;
        if (!canAdvance()) setPlaying(false);
        updatePanel();
      } else if (!advancing && canAdvance()) {
        clock = 0;
        void advanceLive();
      }
    }
  }
  requestAnimationFrame(draw);
  if (now-lastPaintAt<31) return;
  lastPaintAt = now;
  const motionTime = reducedMotion.matches ? 0 : now;
  ctx.drawImage(backdrop, 0, 0);
  seaAndLanterns(motionTime);
  if (replay) {
    const frame = replay.frames[index];
    const prior = replay.frames[Math.max(0,index - 1)];
    const mix = playing && !reducedMotion.matches ? Math.min(1, clock / (period * .75)) : 1;
    if (frame.pools.some((pool) => pool.open && pool.remaining > 0)) {
      rect(ctx,"#2e645f",338,158,52,3);rect(ctx,"#93d5be",349,159,30,1);
    }
    sprites = frame.agents.map((agent, i) => {
      const to = position(agent);
      const before = prior.agents[i];
      const from = before && before.status === "active" ? position(before) : to;
      return { agent, moving: mix < 1 && (from.x !== to.x || from.y !== to.y), x: from.x+(to.x-from.x)*mix, y: from.y+(to.y-from.y)*mix };
    }).sort((a,b)=>a.y-b.y);
    for (const s of sprites) passenger(ctx,s.agent,s.x,s.y,motionTime,s.moving);
    drawMarkers(clock,period);
  }
}

function setPlaying(value) {
  playing = value;
  byId("play").textContent = value ? "Pause" : "Play";
}

function canAdvance() {
  return index < replay.frames.length - 1 || Boolean(replay.session_id && !replay.frames.at(-1).finished);
}

function formatSource(agent) {
  if (!agent.decision_source) return "—";
  if (agent.decision_source === "jev_mock") return `Jev mock (${agent.model_id || "jev"})`;
  if (agent.decision_source === "local_fallback") return `Local fallback (${agent.fallback_reason || "fallback"})`;
  if (agent.decision_source === "forced_local_wait") return "Forced local WAIT";
  if (agent.decision_source === "local_policy") return "Local policy";
  return display(agent.decision_source);
}

function updatePanel() {
  const frame = replay.frames[index];
  const a = frame.agents.find((agent) => agent.id === selected) || frame.agents[0];
  let decision = a;
  let decisionTick = frame.tick;
  for (let i = index - 1; !decision.action && i >= 0; i--) {
    const previous = replay.frames[i].agents.find((agent) => agent.id === a.id && agent.action);
    if (previous) {
      decision = previous;
      decisionTick = replay.frames[i].tick;
    }
  }
  const roomName = areas[a.node]?.label || display(a.node);
  byId("passenger").value = a.id;
  byId("tick").textContent = `${frame.tick} / ${replay.deadline_ticks ?? replay.frames.at(-1).tick}`;
  byId("timeline").value = index;
  byId("name").textContent = a.name;
  byId("profile").textContent = display(a.archetype);
  byId("area").textContent = roomName;
  byId("status").textContent = display(a.status);
  byId("source").textContent = formatSource(decision);
  byId("decision-label").textContent = decision.action ? `Latest decision · tick ${decisionTick}` : "Latest decision";
  byId("action").textContent = decision.forced_wait ? "WAIT · forced" : (decision.action || "—");
  byId("resolution").textContent = describeResolution(a.terminal_reason || a.resolution, frame);
  const choices = Object.entries(decision.probabilities || {})
    .filter(([,p])=>p>0).sort((a,b)=>b[1]-a[1]).slice(0,3);
  const bars = choices.map(([action, probability]) => {
    const row = document.createElement("div");
    const label = document.createElement("span");
    const meter = document.createElement("meter");
    const percentage = document.createElement("span");
    row.className = "choice";
    label.textContent = action;
    meter.max = 1;
    meter.value = probability;
    meter.setAttribute("aria-label", `${action} probability`);
    percentage.textContent = `${Math.round(probability * 100)}%`;
    row.append(label,meter,percentage);
    return row;
  });
  byId("choices").replaceChildren(...bars);
  for (const [id,value] of [["stress",a.stress],["hazard",a.cumulative_hazard]]) {
    byId(`${id}-meter`).value = value;
    byId(id).textContent = Number(value).toFixed(2);
  }
  byId("active-count").textContent = frame.counts.active;
  byId("safe-count").textContent = frame.counts.safe;
  const seats = frame.pools.reduce((sum,pool)=>sum+pool.remaining,0);
  byId("seat-count").textContent = seats;
  const clockLabel = byId("countdown");
  clockLabel.hidden = !replay.session_id;
  const remaining = Math.max(0, (replay.deadline_ticks || 0) - frame.tick);
  clockLabel.textContent = `${remaining}s to sinking`;
  clockLabel.classList.toggle("urgent", remaining <= 10);
  const sunk = replay.session_id && remaining === 0;
  byId("phase").textContent = sunk ? "Ship sunk" : frame.finished ? "Evacuation complete" : seats === 0 ? "Lifeboats full" : frame.pools.some((p)=>p.open) ? "Boarding window open" : "Boarding window closed";
  byId("decision-cues").hidden = !replay.session_id;
  byId("cue-threat").textContent = decision.cues ? Number(decision.cues.threat).toFixed(2) : "—";
  byId("cue-ambiguity").textContent = decision.cues ? Number(decision.cues.ambiguity).toFixed(2) : "—";
  byId("pressure").textContent = `${Math.round(100 * (frame.deadline_pressure || 0))}%`;
  byId("results").hidden = !replay.session_id;
  if (replay.session_id) renderResults(frame.agents);
  byId("step").disabled = advancing || !canAdvance();
  const list = byId("events");
  list.replaceChildren();
  const relevant = recentEvents.filter((event)=>event.index<=index).slice(-4).reverse();
  if (!relevant.length) {
    const item = document.createElement("li");
    item.textContent = "No movement recorded yet.";
    list.append(item);
  }
  for (const event of relevant) {
    const item = document.createElement("li");
    const time = document.createElement("time");
    time.textContent = `T${event.tick}`;
    item.append(time, `${event.name} · ${event.resolution}`);
    list.append(item);
  }
}

function renderResults(agents) {
  const types = new Map();
  for (const agent of agents) {
    const counts = types.get(agent.archetype) || { safe: 0, aboard: 0 };
    counts.aboard += 1;
    if (agent.status === "safe") counts.safe += 1;
    types.set(agent.archetype, counts);
  }
  const rows = [...types.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([type, counts]) => {
    const row = document.createElement("tr");
    row.insertCell().textContent = display(type);
    row.insertCell().textContent = `${counts.safe} / ${counts.aboard}`;
    return row;
  });
  byId("personality-results").replaceChildren(...rows);
}

async function post(url, body) {
  const response = await fetch(url, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The simulation request failed.");
  return data;
}

function appendEvents(frame, i) {
  for (const agent of frame.agents) {
    const { name, resolution } = agent;
    if (resolution && resolution !== "wait" && resolution !== "terminal") {
      recentEvents.push({index:i,tick:frame.tick,name,resolution:describeResolution(resolution,frame)});
    }
  }
}

async function advanceLive() {
  if (advancing || loading || !replay?.session_id || replay.frames.at(-1).finished) return;
  const run = replay;
  const previous = run.frames.at(-1);
  advancing = true;
  updatePanel();
  try {
    const { frame, outcome } = await post("/api/pixel/live/step", { session_id: run.session_id, tick: previous.tick });
    if (replay !== run) return;
    byId("notice").textContent = "";
    if (frame.tick !== previous.tick + 1) throw new Error("Unexpected simulation tick. Start a new run to continue.");
    run.frames.push(frame);
    run.outcome = outcome;
    appendEvents(frame, run.frames.length - 1);
    if (index === run.frames.length - 2) { index += 1; clock = 0; }
    byId("timeline").max = run.frames.length - 1;
    if (frame.finished) setPlaying(false);
  } catch (error) {
    if (replay === run) {
      setPlaying(false);
      byId("notice").textContent = error.message;
    }
  } finally {
    advancing = false;
    if (replay) updatePanel();
  }
}

function seek(i) {
  if (!replay) return;
  index = Math.max(0,Math.min(replay.frames.length-1,i));
  clock = 0;
  setPlaying(false);
  updatePanel();
}

async function loadRun() {
  if (loading) return;
  const seed = Number(byId("seed").value);
  if (!Number.isSafeInteger(seed) || seed < 0) {
    byId("notice").textContent = "Enter a non-negative whole number for the seed.";
    return;
  }
  byId("load").disabled = loading = true;
  byId("notice").textContent = "";
  setPlaying(false);
  try {
    let data;
    if (byId("run-mode").value === "live") {
      const passengers = Number(byId("population").value);
      const started = await post("/api/pixel/live/start", {
        seed, passengers, seats: Number(byId("seats").value), deadline_ticks: Number(byId("deadline").value),
        scenario: byId("live-scenario").value,
        profiles: roster.slice(0, passengers).map((select) => select.value),
      });
      data = { ...started, frames: [started.frame] };
    } else {
      const params = new URLSearchParams({seed, scenario:byId("scenario").value, policy:byId("policy-mode").value});
      const response = await fetch(`/api/pixel/replay?${params}`);
      data = await response.json();
      if (!response.ok) throw new Error(data.error || "Could not load this run.");
    }
    if (!data.frames?.[0]?.agents?.length) throw new Error("The simulator returned an empty run.");
    replay = data;
    recentEvents = [];
    replay.frames.forEach(appendEvents);
    const choices = byId("passenger");
    choices.replaceChildren(...replay.frames[0].agents.map((agent)=>new Option(agent.name,agent.id)));
    byId("timeline").max = replay.frames.length-1;
    byId("policy").textContent = replay.session_id ? "LIVE · LOCAL" : replay.jev_pilot
      ? `JEV MOCK · ${replay.jev_pilot.jev_decisions}/${replay.jev_pilot.cap}`
      : "LOCAL POLICY";
    for (const id of ["play","step","restart","timeline","passenger"]) byId(id).disabled = false;
    seek(0);
  } catch (error) {
    byId("notice").textContent = error.message;
  } finally {
    byId("load").disabled = loading = false;
  }
}

byId("setup").addEventListener("submit", (event)=>{event.preventDefault();void loadRun();});
byId("run-mode").addEventListener("change", () => {
  const live = byId("run-mode").value === "live";
  for (const el of document.querySelectorAll("[data-live]")) el.hidden = !live;
  for (const el of document.querySelectorAll("[data-recorded]")) el.hidden = live;
  for (const id of ["population", "seats", "deadline"]) byId(id).disabled = !live;
  byId("load").textContent = live ? "New run" : "Load replay";
});
byId("population").addEventListener("input", updateSetup);
byId("live-scenario").addEventListener("change", updateSetup);
byId("play").addEventListener("click", ()=>{
  if (loading || !replay) return;
  if (!canAdvance()) seek(0);
  setPlaying(!playing);
});
byId("step").addEventListener("click", ()=>{
  if (index < replay.frames.length - 1) seek(index+1);
  else { setPlaying(false); void advanceLive(); }
});
byId("restart").addEventListener("click", ()=>seek(0));
byId("timeline").addEventListener("input", (event)=>seek(Number(event.target.value)));
byId("passenger").addEventListener("change", (event)=>{selected=event.target.value;updatePanel();});
canvas.addEventListener("click", (event) => {
  if (!replay || !sprites.length) return;
  const r = canvas.getBoundingClientRect();
  const cx = ((event.clientX - r.left) / r.width) * canvas.width;
  const cy = ((event.clientY - r.top) / r.height) * canvas.height;
  let best = null, bestDist = 14;
  for (const s of sprites) {
    const d = Math.hypot(s.x - cx, s.y - cy);
    if (d < bestDist) { best = s.agent.id; bestDist = d; }
  }
  if (best) { selected = best; updatePanel(); }
});
document.addEventListener("visibilitychange", ()=>{ if (document.hidden) { setPlaying(false);lastFrameAt=null; } });
requestAnimationFrame(draw);
updateSetup();
void loadRun();
