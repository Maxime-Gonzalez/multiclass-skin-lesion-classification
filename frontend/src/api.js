const BASE = import.meta.env.VITE_API_URL || "";

async function request(path, options) {
  let res;
  try {
    res = await fetch(BASE + path, options);
  } catch {
    throw new Error("Cannot reach the server. Check that the backend is running (uvicorn app:app --port 8000).");
  }
  if (!res.ok) {
    let msg = `Server error (${res.status}).`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") msg = body.detail;
      else if (Array.isArray(body.detail)) msg = body.detail.map((d) => d.msg).join(" ");
    } catch {
      /* keep the default message */
    }
    throw new Error(msg);
  }
  return res;
}

export async function getModels() {
  return (await request("/api/models")).json();
}

export async function getSamples() {
  return (await request("/api/samples")).json();
}

export async function getSampleFile(name) {
  const blob = await (await request(`/api/samples/${encodeURIComponent(name)}`)).blob();
  return new File([blob], name, { type: blob.type || "image/jpeg" });
}

export async function predict(file, model, targetClass) {
  const form = new FormData();
  form.append("file", file);
  form.append("model", model);
  if (targetClass) form.append("target_class", targetClass);
  return (await request("/api/predict", { method: "POST", body: form })).json();
}
