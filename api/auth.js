module.exports = async function handler(request, response) {
  response.setHeader("Cache-Control", "no-store");

  if (request.method !== "POST") {
    response.setHeader("Allow", "POST");
    return response.status(405).json({ ok: false, error: "Method not allowed." });
  }

  const backendUrl = process.env.AERIS_BACKEND_URL;
  const dashboardToken = process.env.AERIS_DASHBOARD_TOKEN;
  if (!backendUrl || !dashboardToken) {
    return response.status(503).json({ ok: false, error: "Public dashboard access is not configured." });
  }

  let upstream;
  try {
    upstream = await fetch(new URL("/api/auth", backendUrl), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token: dashboardToken }),
      cache: "no-store",
    });
  } catch (error) {
    console.error("Aeris backend authentication request failed.", error);
    return response.status(502).json({ ok: false, error: "Could not reach the Aeris backend." });
  }

  if (!upstream.ok) {
    return response.status(502).json({ ok: false, error: "Could not sign in to the Aeris backend." });
  }

  const cookie = upstream.headers.get("set-cookie");
  if (!cookie) {
    return response.status(502).json({ ok: false, error: "The Aeris backend did not issue a dashboard session." });
  }

  response.setHeader("Set-Cookie", cookie);
  return response.status(200).json({ ok: true });
};
