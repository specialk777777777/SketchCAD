// Talks to the worker that runs the CAD engine, and keeps the autosave.
const worker = new Worker("./worker.js", { type: "module" });
const waiting = new Map();
let next = 1;
export const events = { boot() {}, progress() {}, fatal() {} };

export const ready = new Promise((resolve) => {
  worker.onmessage = ({ data }) => {
    if (data.type === "result") {
      const w = waiting.get(data.id);
      waiting.delete(data.id);
      data.error ? w.reject(new Error(data.error)) : w.resolve(data.result);
    } else if (data.type === "ready") resolve(data.schema);
    else if (data.type === "fatal") events.fatal(data.error);
    else events[data.type]?.(data);
  };
});
worker.onerror = (e) => events.fatal(e.message || "The CAD engine stopped.");

export function send(cmd, args, bytes) {
  return new Promise((resolve, reject) => {
    const id = next++;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, cmd, args, bytes }, bytes ? [bytes.buffer] : []);
  });
}

// ---- autosave: the whole project as one file in the browser's own storage
function db() {
  return new Promise((resolve, reject) => {
    const r = indexedDB.open("sketchcad", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("files");
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
}

async function tx(mode, fn) {
  const d = await db();
  try {
    return await new Promise((resolve, reject) => {
      const t = d.transaction("files", mode);
      const r = fn(t.objectStore("files"));
      t.oncomplete = () => resolve(r.result);
      t.onerror = t.onabort = () => reject(t.error);
    });
  } finally {
    d.close();
  }
}

export const store = {
  put: (key, value) => tx("readwrite", (s) => s.put(value, key)),
  get: (key) => tx("readonly", (s) => s.get(key)),
};
