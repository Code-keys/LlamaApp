package com.lamma.vulkan;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Minimal HTTP server exposing {@link InferenceEngine} with an Anthropic
 * "Messages API" compatible surface (the format Claude Code / Anthropic SDKs speak).
 *
 * Endpoints:
 *   GET  /health
 *   GET  /v1/models
 *   POST /v1/messages               (stream=false -> JSON, stream=true -> SSE)
 *   POST /v1/messages/count_tokens  (rough estimate)
 *
 * Auth: header "x-api-key: KEY" or "Authorization: Bearer KEY"; null/empty key disables the check.
 * Clients: set ANTHROPIC_BASE_URL=http://127.0.0.1:PORT and ANTHROPIC_API_KEY=KEY.
 *
 * Limitation: the native engine keeps ONE shared conversation (KV cache). Each request
 * therefore sends only the last user message (plus the system prompt, if any) and the
 * model remembers earlier turns of the shared session.
 */
public final class ClaudeApiServer {

    public static final String MODEL_ID = "eluma-local";
    private static final int MAX_BODY = 4 * 1024 * 1024;
    private static final int DEFAULT_MAX_TOKENS = 512;

    /** Receives human-readable API traffic lines (prompt in / reply out). Any thread. */
    public interface LogListener {
        void onLog(String line);
    }

    private static volatile LogListener logListener;

    public static void setLogListener(LogListener l) {
        logListener = l;
    }

    private static void log(String line) {
        LogListener l = logListener;
        if (l != null) l.onLog(line);
    }

    private static String clip(String s) {
        return s.length() > 2000 ? s.substring(0, 2000) + "…(" + s.length() + " chars)" : s;
    }

    private final int port;
    private final String apiKey;
    private final ExecutorService pool = Executors.newCachedThreadPool();
    private volatile boolean running;
    private ServerSocket serverSocket;

    public ClaudeApiServer(int port, String apiKey) {
        this.port = port;
        this.apiKey = apiKey;
    }

    public synchronized void start() throws IOException {
        if (running) return;
        // Loopback only: reachable by other apps on this device, not from the network.
        serverSocket = new ServerSocket(port, 16, InetAddress.getByName("127.0.0.1"));
        running = true;
        Thread t = new Thread(() -> {
            while (running) {
                try {
                    Socket s = serverSocket.accept();
                    pool.execute(() -> handle(s));
                } catch (IOException e) {
                    if (running) android.util.Log.w("LammaVulkan", "accept failed", e);
                }
            }
        }, "claude-api-accept");
        t.setDaemon(true);
        t.start();
    }

    public synchronized void stop() {
        running = false;
        try {
            if (serverSocket != null) serverSocket.close();
        } catch (IOException ignored) {
        }
        pool.shutdownNow();
    }

    // ---------------------------------------------------------------- HTTP

    private static final class Request {
        String method, path;
        Map<String, String> headers = new HashMap<>();
        byte[] body = new byte[0];
    }

    private void handle(Socket s) {
        try (Socket sock = s) {
            sock.setSoTimeout(30000);
            Request req = readRequest(sock.getInputStream());
            if (req == null) return;
            OutputStream out = sock.getOutputStream();
            route(req, out);
            out.flush();
        } catch (Exception e) {
            android.util.Log.w("LammaVulkan", "request failed", e);
        }
    }

    private Request readRequest(InputStream in) throws IOException {
        ByteArrayOutputStream head = new ByteArrayOutputStream();
        int state = 0, b;
        while (state < 4 && (b = in.read()) != -1) {
            head.write(b);
            if (head.size() > 16 * 1024) return null;
            if ((state % 2 == 0 && b == '\r') || (state % 2 == 1 && b == '\n')) state++;
            else state = (b == '\r') ? 1 : 0;
        }
        if (state < 4) return null;
        String[] lines = new String(head.toByteArray(), StandardCharsets.ISO_8859_1).split("\r\n");
        String[] first = lines[0].split(" ");
        if (first.length < 2) return null;
        Request r = new Request();
        r.method = first[0];
        r.path = first[1].split("\\?")[0];
        for (int i = 1; i < lines.length; i++) {
            int c = lines[i].indexOf(':');
            if (c > 0) {
                r.headers.put(lines[i].substring(0, c).trim().toLowerCase(Locale.ROOT),
                        lines[i].substring(c + 1).trim());
            }
        }
        String cl = r.headers.get("content-length");
        if (cl != null) {
            int n;
            try {
                n = Integer.parseInt(cl);
            } catch (NumberFormatException e) {
                return null;
            }
            if (n < 0 || n > MAX_BODY) return null;
            byte[] body = new byte[n];
            int off = 0;
            while (off < n) {
                int k = in.read(body, off, n - off);
                if (k < 0) return null;
                off += k;
            }
            r.body = body;
        }
        return r;
    }

    private boolean authorized(Request r) {
        if (apiKey == null || apiKey.isEmpty()) return true; // key check disabled
        String k = r.headers.get("x-api-key");
        if (k == null) {
            String a = r.headers.get("authorization");
            if (a != null && a.regionMatches(true, 0, "Bearer ", 0, 7)) k = a.substring(7).trim();
        }
        return apiKey.equals(k);
    }

    private void route(Request r, OutputStream out) throws IOException {
        if (r.method.equals("OPTIONS")) {
            writeJson(out, 204, "No Content", null);
            return;
        }
        if (r.method.equals("GET") && (r.path.equals("/") || r.path.equals("/health"))) {
            writeJson(out, 200, "OK", obj("status", "ok", "model_loaded", InferenceEngine.getInstance().isModelLoaded()));
            return;
        }
        if (!authorized(r)) {
            writeError(out, 401, "Unauthorized", "authentication_error", "invalid x-api-key");
            return;
        }
        if (r.method.equals("GET") && r.path.equals("/v1/models")) {
            JSONObject m = obj("type", "model", "id", MODEL_ID, "display_name", "eLuma local model",
                    "created_at", "2025-01-01T00:00:00Z");
            JSONArray data = new JSONArray().put(m);
            writeJson(out, 200, "OK", obj("data", data, "has_more", false, "first_id", MODEL_ID, "last_id", MODEL_ID));
        } else if (r.method.equals("POST") && r.path.equals("/v1/messages")) {
            handleMessages(r, out);
        } else if (r.method.equals("POST") && r.path.equals("/v1/messages/count_tokens")) {
            try {
                JSONObject body = new JSONObject(new String(r.body, StandardCharsets.UTF_8));
                int chars = buildPrompt(body).length();
                writeJson(out, 200, "OK", obj("input_tokens", Math.max(1, chars / 4)));
            } catch (JSONException e) {
                writeError(out, 400, "Bad Request", "invalid_request_error", "invalid JSON: " + e.getMessage());
            }
        } else {
            writeError(out, 404, "Not Found", "not_found_error", "no route " + r.method + " " + r.path);
        }
    }

    // ------------------------------------------------------------ Messages API

    private void handleMessages(Request r, OutputStream out) throws IOException {
        JSONObject body;
        try {
            body = new JSONObject(new String(r.body, StandardCharsets.UTF_8));
        } catch (JSONException e) {
            writeError(out, 400, "Bad Request", "invalid_request_error", "invalid JSON: " + e.getMessage());
            return;
        }
        String prompt = buildPrompt(body);
        if (prompt.isEmpty()) {
            writeError(out, 400, "Bad Request", "invalid_request_error", "messages must contain a user text message");
            return;
        }
        if (!InferenceEngine.getInstance().isModelLoaded()) {
            writeError(out, 503, "Service Unavailable", "api_error", "no model loaded; open eLuma and pick a GGUF model");
            return;
        }
        int maxTokens = body.optInt("max_tokens", DEFAULT_MAX_TOKENS);
        if (maxTokens <= 0) maxTokens = DEFAULT_MAX_TOKENS;
        boolean stream = body.optBoolean("stream", false);
        String model = body.optString("model", MODEL_ID);
        String id = "msg_" + UUID.randomUUID().toString().replace("-", "");
        int inputTokens = Math.max(1, prompt.length() / 4);

        final long t0 = System.currentTimeMillis();
        log("API ← " + (stream ? "[stream] " : "") + "prompt:\n" + clip(prompt));
        if (!stream) {
            final CountDownLatch done = new CountDownLatch(1);
            final AtomicReference<String> text = new AtomicReference<>();
            final AtomicReference<Throwable> err = new AtomicReference<>();
            InferenceEngine.getInstance().generateReply(prompt, maxTokens, new InferenceEngine.ReplyListener() {
                @Override public void onComplete(String reply) { text.set(reply); done.countDown(); }
                @Override public void onError(Throwable t) { err.set(t); done.countDown(); }
            });
            try {
                done.await();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
            if (err.get() != null) {
                log("API ✗ error: " + err.get());
                writeError(out, 500, "Internal Server Error", "api_error", String.valueOf(err.get().getMessage()));
                return;
            }
            String reply = text.get();
            log("API → reply (" + (System.currentTimeMillis() - t0) + " ms):\n" + clip(reply));
            int outTokens = Math.max(1, reply.length() / 4);
            JSONObject msg = messageObject(id, model, reply, outTokens >= maxTokens ? "max_tokens" : "end_turn",
                    inputTokens, outTokens);
            writeJson(out, 200, "OK", msg);
            return;
        }

        // ---- streaming (SSE)
        out.write(("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                + "Connection: close\r\n\r\n").getBytes(StandardCharsets.ISO_8859_1));
        final OutputStream o = out;
        final boolean[] alive = {true};
        sse(o, alive, "message_start", obj("type", "message_start",
                "message", messageObject(id, model, null, null, inputTokens, 0)));
        sse(o, alive, "content_block_start", obj("type", "content_block_start", "index", 0,
                "content_block", obj("type", "text", "text", "")));
        sse(o, alive, "ping", obj("type", "ping"));

        final CountDownLatch done = new CountDownLatch(1);
        final int limit = maxTokens;
        final StringBuilder acc = new StringBuilder();
        InferenceEngine.getInstance().sendUserPrompt(prompt, maxTokens, new InferenceEngine.TokenListener() {
            @Override public void onToken(String chunk) {
                acc.append(chunk);
                sse(o, alive, "content_block_delta", obj("type", "content_block_delta", "index", 0,
                        "delta", obj("type", "text_delta", "text", chunk)));
            }
            @Override public void onComplete(int generatedTokens) {
                log("API → reply (" + generatedTokens + " tokens, "
                        + (System.currentTimeMillis() - t0) + " ms):\n" + clip(acc.toString()));
                sse(o, alive, "content_block_stop", obj("type", "content_block_stop", "index", 0));
                sse(o, alive, "message_delta", obj("type", "message_delta",
                        "delta", obj("stop_reason", generatedTokens >= limit ? "max_tokens" : "end_turn",
                                "stop_sequence", JSONObject.NULL),
                        "usage", obj("output_tokens", generatedTokens)));
                sse(o, alive, "message_stop", obj("type", "message_stop"));
                done.countDown();
            }
            @Override public void onError(Throwable t) {
                log("API ✗ error: " + t);
                sse(o, alive, "error", obj("type", "error",
                        "error", obj("type", "api_error", "message", String.valueOf(t.getMessage()))));
                done.countDown();
            }
        });
        try {
            done.await();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    /** system prompt (if any) + text of the last user message. */
    static String buildPrompt(JSONObject body) {
        StringBuilder sb = new StringBuilder();
        String system = contentText(body.opt("system"));
        JSONArray msgs = body.optJSONArray("messages");
        String user = "";
        if (msgs != null) {
            for (int i = msgs.length() - 1; i >= 0; i--) {
                JSONObject m = msgs.optJSONObject(i);
                if (m != null && "user".equals(m.optString("role"))) {
                    user = contentText(m.opt("content"));
                    break;
                }
            }
        }
        if (user.isEmpty()) return "";
        if (!system.isEmpty()) sb.append(system).append("\n\n");
        return sb.append(user).toString();
    }

    private static String contentText(Object c) {
        if (c == null || c == JSONObject.NULL) return "";
        if (c instanceof String) return ((String) c).trim();
        if (c instanceof JSONArray) {
            JSONArray a = (JSONArray) c;
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < a.length(); i++) {
                JSONObject b = a.optJSONObject(i);
                if (b != null && "text".equals(b.optString("type"))) {
                    if (sb.length() > 0) sb.append("\n");
                    sb.append(b.optString("text"));
                }
            }
            return sb.toString().trim();
        }
        return "";
    }

    private static JSONObject messageObject(String id, String model, String text, String stop,
                                            int in, int outTok) {
        JSONArray content = new JSONArray();
        if (text != null) content.put(obj("type", "text", "text", text));
        return obj("id", id, "type", "message", "role", "assistant", "model", model,
                "content", content,
                "stop_reason", stop == null ? JSONObject.NULL : stop,
                "stop_sequence", JSONObject.NULL,
                "usage", obj("input_tokens", in, "output_tokens", outTok));
    }

    // ------------------------------------------------------------ helpers

    /** Build a JSONObject from alternating key/value args. */
    private static JSONObject obj(Object... kv) {
        JSONObject o = new JSONObject();
        try {
            for (int i = 0; i + 1 < kv.length; i += 2) o.put((String) kv[i], kv[i + 1]);
        } catch (JSONException e) {
            throw new IllegalStateException(e);
        }
        return o;
    }

    private void sse(OutputStream o, boolean[] alive, String event, JSONObject data) {
        if (!alive[0]) return; // client went away; the native generation still runs to completion
        try {
            synchronized (o) {
                o.write(("event: " + event + "\ndata: " + data + "\n\n").getBytes(StandardCharsets.UTF_8));
                o.flush();
            }
        } catch (IOException e) {
            alive[0] = false;
        }
    }

    private void writeError(OutputStream out, int code, String reason, String type, String msg) throws IOException {
        writeJson(out, code, reason, obj("type", "error", "error", obj("type", type, "message", msg)));
    }

    private void writeJson(OutputStream out, int code, String reason, JSONObject json) throws IOException {
        byte[] b = json == null ? new byte[0] : json.toString().getBytes(StandardCharsets.UTF_8);
        String head = "HTTP/1.1 " + code + " " + reason + "\r\n"
                + "Content-Type: application/json; charset=utf-8\r\n"
                + "Content-Length: " + b.length + "\r\n"
                + "Connection: close\r\n\r\n";
        out.write(head.getBytes(StandardCharsets.ISO_8859_1));
        out.write(b);
    }
}
