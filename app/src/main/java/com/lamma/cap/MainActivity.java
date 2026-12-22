package com.lamma.cap;

import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.provider.OpenableColumns;
import android.view.View;
import android.content.Intent;
import android.content.SharedPreferences;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageButton;
import android.widget.RadioGroup;
import android.widget.Switch;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.recyclerview.widget.LinearLayoutManager;
import androidx.recyclerview.widget.RecyclerView;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * A minimal CPU-inference llama.cpp chat app (pure Java).
 *
 * Flow: pick a GGUF -> (copy to app storage + load on HTP / GPU) ->
 * type a message -> "process输入" -> show the complete reply in the chat list at once.
 *
 * Top bar: ≡ opens the status panel (latest + history), eLuma title,
 * ✔ opens the settings panel (backend / max tokens).
 */
public class MainActivity extends AppCompatActivity {

    private TextView statusLatestTv;
    private TextView statusHistoryTv;
    private ScrollView statusHistoryScroll;
    private RecyclerView messagesRv;
    private EditText userInputEt;
    private ImageButton sendBtn;
    private RadioGroup backendGroup;
    private View statusPanel;
    private View settingsPanel;
    private EditText maxTokensEt;

    private boolean isModelReady = false;
    private String selectedBackend = "cpu";
    private String currentModelPath;
    private final List<Message> messages = new ArrayList<>();
    private final List<String> statusHistory = new ArrayList<>();
    private final StringBuilder lastAssistant = new StringBuilder();
    private MessageAdapter adapter;

    private final ExecutorService io = Executors.newSingleThreadExecutor();

    private final ActivityResultLauncher<String[]> openModel =
            registerForActivityResult(new ActivityResultContracts.OpenDocument(), uri -> {
                if (uri != null) {
                    importModel(uri);
                }
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        statusLatestTv = findViewById(R.id.status_latest);
        statusHistoryTv = findViewById(R.id.status_history);
        statusHistoryScroll = findViewById(R.id.status_history_scroll);
        messagesRv = findViewById(R.id.messages);
        userInputEt = findViewById(R.id.user_input);
        sendBtn = findViewById(R.id.send_btn);
        backendGroup = findViewById(R.id.backend_group);
        statusPanel = findViewById(R.id.status_panel);
        settingsPanel = findViewById(R.id.settings_panel);
        maxTokensEt = findViewById(R.id.max_tokens);

        // ≡ -> status panel (latest + history); ✔ -> settings panel.
        findViewById(R.id.status_btn).setOnClickListener(v ->
                togglePanel(statusPanel, /* pivotRight= */ false));
        findViewById(R.id.settings_btn).setOnClickListener(v ->
                togglePanel(settingsPanel, /* pivotRight= */ true));

        backendGroup.setOnCheckedChangeListener((group, checkedId) -> {
            String backend = checkedId == R.id.backend_htp ? "htp"
                    : checkedId == R.id.backend_opencl ? "opencl" : "cpu";
            if (backend.equals(selectedBackend)) {
                return;
            }
            selectedBackend = backend;
            if (currentModelPath != null) {
                // Model already picked: reload it on the new backend.
                loadModel(currentModelPath);
            }
        });

        LinearLayoutManager lm = new LinearLayoutManager(this);
        lm.setStackFromEnd(true);
        messagesRv.setLayoutManager(lm);
        adapter = new MessageAdapter(messages);
        messagesRv.setAdapter(adapter);

        // Expose the engine to other apps as a local Claude-style HTTP API.
        setupApiSettings();
        startApiService();

        // First line of the status panel: engine state; API traffic goes into the history.
        final TextView stateTv = findViewById(R.id.engine_state);
        InferenceEngine.getInstance().setStateListener(st -> runOnUiThread(() -> showEngineState(stateTv, st)));
        showEngineState(stateTv, InferenceEngine.getInstance().getState());
        ClaudeApiServer.setLogListener(line -> postStatus(line, false));

        // Initialize the llama.cpp backend (HTP / OpenCL register themselves).
        io.execute(() -> {
            String initinfo = InferenceEngine.getInstance().initialize();
            postStatus("Backend: " + initinfo + "\nPick a GGUF model to begin.");

            String info = InferenceEngine.getInstance().systemInfo();
            postStatus("Backend: " + info + "\nPick a GGUF model to begin.");
        });

        sendBtn.setOnClickListener(v -> {
            if (isModelReady) {
                handleUserInput();
            } else {
                openModel.launch(new String[]{"*/*"});
            }
        });

        // Automation hook: load a model directly, bypassing the SAF picker.
        //   adb shell am start -n com.lamma.vulkan/.MainActivity \
        //       -e modelPath /sdcard/model.gguf -e backend htp
        // (backend: "cpu" | "htp" | "opencl", default "htp")
        Intent hookIntent = getIntent();
        String hookModel = hookIntent != null ? hookIntent.getStringExtra("modelPath") : null;
        if (hookModel != null) {
            String hookBackend = hookIntent.getStringExtra("backend");
            if (hookBackend == null || hookBackend.isEmpty()) {
                hookBackend = "htp";
            }
            selectedBackend = hookBackend;
            backendGroup.check(hookBackend.equals("htp") ? R.id.backend_htp
                    : hookBackend.equals("opencl") ? R.id.backend_opencl : R.id.backend_cpu);
            currentModelPath = hookModel;
            loadModel(hookModel);
        }
    }

    /**
     * Show/hide one of the top-bar panels (status / settings) with a small scale
     * animation. Opening one panel closes the other.
     */
    private void togglePanel(View panel, boolean pivotRight) {
        View other = (panel == statusPanel) ? settingsPanel : statusPanel;
        if (panel.getVisibility() == View.VISIBLE) {
            panel.animate()
                    .scaleX(0f).scaleY(0f).setDuration(150)
                    .withEndAction(() -> panel.setVisibility(View.GONE))
                    .start();
            return;
        }
        other.setVisibility(View.GONE);
        panel.setVisibility(View.VISIBLE);
        panel.setScaleX(0f);
        panel.setScaleY(0f);
        panel.post(() -> {
            panel.setPivotX(pivotRight ? panel.getWidth() : 0f);
            panel.setPivotY(0f);
            panel.animate().scaleX(1f).scaleY(1f).setDuration(150).start();
        });
    }

    /** Record a timestamped status entry; updates "Latest" and the scrolling history. */
    private void postStatus(String msg) {
        postStatus(msg, true);
    }

    /** @param updateLatest false = append to the history only (used for API traffic). */
    private void postStatus(String msg, boolean updateLatest) {
        runOnUiThread(() -> {
            String entry = new SimpleDateFormat("HH:mm:ss", Locale.US).format(new Date())
                    + "  " + msg;
            statusHistory.add(entry);

            if (updateLatest) {
                statusLatestTv.setText(msg);
            }

            StringBuilder sb = new StringBuilder();
            for (String s : statusHistory) {
                if (sb.length() > 0) {
                    sb.append("\n\n");
                }
                sb.append(s);
            }
            statusHistoryTv.setText(sb.toString());
            statusHistoryScroll.post(() ->
                    statusHistoryScroll.fullScroll(View.FOCUS_DOWN));
        });
    }

    private void importModel(Uri uri) {
        sendBtn.setEnabled(false);
        userInputEt.setHint("Importing model...");
        postStatus("Importing model from:\n" + uri);

        io.execute(() -> {
            String name = displayName(uri);
            if (name == null) {
                name = "imported_model.gguf";
            }
            File dir = new File(getFilesDir(), "models");
            dir.mkdirs();
            File outFile = new File(dir, name.endsWith(".gguf") ? name : name + ".gguf");

            if (!outFile.exists()) {
                copyUriToFile(uri, outFile);
            }

            currentModelPath = outFile.getAbsolutePath();
            loadModel(currentModelPath);
        });
    }

    private void showEngineState(TextView tv, String state) {
        int color;
        switch (state) {
            case "running": color = 0xFFE67E22; break;   // orange
            case "prepared": color = 0xFF2E9E4F; break;  // green
            case "loading": color = 0xFF2F7DD1; break;   // blue
            default: color = 0xFF888888;                 // grey
        }
        tv.setText("● Engine: " + state);
        tv.setTextColor(color);
    }

    private void startApiService() {
        try {
            ApiServerService.start(this);
        } catch (RuntimeException e) {
            android.util.Log.w("LammaVulkan", "API service not started", e);
        }
    }

    /** Bind the "API server" section of the settings panel to SharedPreferences "api". */
    private void setupApiSettings() {
        final SharedPreferences prefs = getSharedPreferences(ApiServerService.PREFS, MODE_PRIVATE);
        final Switch enabledSw = findViewById(R.id.api_enabled);
        final Switch requireSw = findViewById(R.id.api_require_key);
        final EditText portEt = findViewById(R.id.api_port);
        final EditText keyEt = findViewById(R.id.api_key);
        final TextView urlTv = findViewById(R.id.api_url);

        enabledSw.setChecked(prefs.getBoolean("enabled", true));
        requireSw.setChecked(prefs.getBoolean("require_key", true));
        portEt.setText(String.valueOf(prefs.getInt("port", ApiServerService.DEFAULT_PORT)));
        keyEt.setText(prefs.getString("api_key", ApiServerService.DEFAULT_API_KEY));
        keyEt.setEnabled(requireSw.isChecked());
        requireSw.setOnCheckedChangeListener((b, on) -> keyEt.setEnabled(on));
        refreshApiUrl(urlTv, prefs);

        ((Button) findViewById(R.id.api_apply)).setOnClickListener(v -> {
            int port;
            try {
                port = Integer.parseInt(portEt.getText().toString().trim());
            } catch (NumberFormatException e) {
                port = -1;
            }
            if (port < 1024 || port > 65535) {
                Toast.makeText(this, "Port must be 1024-65535", Toast.LENGTH_SHORT).show();
                return;
            }
            prefs.edit()
                    .putBoolean("enabled", enabledSw.isChecked())
                    .putBoolean("require_key", requireSw.isChecked())
                    .putInt("port", port)
                    .putString("api_key", keyEt.getText().toString().trim())
                    .apply();
            startApiService();
            refreshApiUrl(urlTv, prefs);
            Toast.makeText(this, enabledSw.isChecked() ? "API server restarted" : "API server stopped",
                    Toast.LENGTH_SHORT).show();
        });
    }

    private void refreshApiUrl(TextView tv, SharedPreferences prefs) {
        if (!prefs.getBoolean("enabled", true)) {
            tv.setText("API server is off");
            return;
        }
        boolean auth = prefs.getBoolean("require_key", true) && !prefs.getString("api_key", "").isEmpty();
        tv.setText("http://127.0.0.1:" + prefs.getInt("port", ApiServerService.DEFAULT_PORT)
                + (auth ? "  (key required)" : "  (no key check)"));
    }

	private void loadModel(String path) {
        sendBtn.setEnabled(false);
        userInputEt.setEnabled(false);
        isModelReady = false;
        backendGroup.setEnabled(false);

        postStatus("Loading model (" + selectedBackend + ")...\n" + path);
        io.execute(() -> {

            boolean ok = InferenceEngine.getInstance().loadModel(path, selectedBackend);

            runOnUiThread(() -> {
                backendGroup.setEnabled(true);
                if (ok) {
                    isModelReady = true;
                    postStatus("Model ready: " + new File(path).getName()
                            + "\n" + InferenceEngine.getInstance().systemInfo());
                    userInputEt.setEnabled(true);
                    userInputEt.setHint("Type and send a message");
                    // ➕ (pick model) becomes ⬆ (send) once the model is ready.
                    sendBtn.setImageResource(R.drawable.ic_send);
                    sendBtn.setContentDescription("Send");
                    sendBtn.setEnabled(true);
                } else {
                    postStatus("Failed to load model:\n" + path);
                    // Still in "pick model" state: keep the ➕ icon.
                    sendBtn.setImageResource(R.drawable.ic_add);
                    sendBtn.setContentDescription("Pick model");
                    sendBtn.setEnabled(true);
                }
            });
        });
    }

    private void handleUserInput() {
        String userMsg = userInputEt.getText().toString();
        if (userMsg.isEmpty()) {
            Toast.makeText(this, "Message is empty", Toast.LENGTH_SHORT).show();
            return;
        }
        userInputEt.setText("");
        userInputEt.setEnabled(false);
        sendBtn.setEnabled(false);

        messages.add(new Message(UUID.randomUUID().toString(), userMsg, true));
        lastAssistant.setLength(0);
        messages.add(new Message(UUID.randomUUID().toString(), "", false));
        adapter.notifyItemInserted(messages.size() - 1);
        messagesRv.scrollToPosition(messages.size() - 1);

        int nPredict = 1024;
        try {
            nPredict = Integer.parseInt(maxTokensEt.getText().toString().trim());
        } catch (NumberFormatException ignored) {
        }

        final long startMs = SystemClock.elapsedRealtime();
        // Stream tokens so the bubble fills live (one-shot generateReply gave no
        // feedback for minutes on CPU, which looked like a frozen UI).
        InferenceEngine.getInstance().sendUserPrompt(userMsg, nPredict, new InferenceEngine.TokenListener() {
            @Override
            public void onToken(String chunk) {
                runOnUiThread(() -> {
                    int idx = messages.size() - 1;
                    lastAssistant.append(chunk);
                    messages.set(idx, messages.get(idx).withContent(lastAssistant.toString()));
                    adapter.notifyItemChanged(idx);
                    messagesRv.scrollToPosition(idx);
                });
            }

            @Override
            public void onComplete(int generatedTokens) {
                final double secs = (SystemClock.elapsedRealtime() - startMs) / 1000.0;
                final double tps = secs > 0 ? generatedTokens / secs : 0;
                runOnUiThread(() -> {
                    int idx = messages.size() - 1;
                    if (lastAssistant.length() == 0) {
                        lastAssistant.append("(no reply)");
                    }
                    lastAssistant.append(String.format(Locale.US,
                            "\n\n⏱ %.1f s · %d tokens · %.1f tok/s · %s",
                            secs, generatedTokens, tps, selectedBackend));
                    messages.set(idx, messages.get(idx).withContent(lastAssistant.toString()));
                    adapter.notifyItemChanged(idx);
                    messagesRv.scrollToPosition(idx);
                    userInputEt.setEnabled(true);
                    sendBtn.setEnabled(true);
                });
            }

            @Override
            public void onError(Throwable t) {
                postStatus("Error: " + t);
                runOnUiThread(() -> {
                    userInputEt.setEnabled(true);
                    sendBtn.setEnabled(true);
                });
            }
        });
    }

    private void copyUriToFile(Uri uri, File outFile) {
        try (InputStream in = getContentResolver().openInputStream(uri);
             OutputStream out = new FileOutputStream(outFile)) {
            if (in != null) {
                byte[] buf = new byte[8192];
                int n;
                while ((n = in.read(buf)) > 0) {
                    out.write(buf, 0, n);
                }
            }
        } catch (IOException e) {
            postStatus("Copy failed: " + e);
        }
    }

    private String displayName(Uri uri) {
        try (android.database.Cursor c = getContentResolver().query(uri, null, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int i = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (i >= 0) {
                    return c.getString(i);
                }
            }
        } catch (Exception ignored) {
        }
        return null;
    }

    @Override
    protected void onDestroy() {
        ClaudeApiServer.setLogListener(null);
        InferenceEngine.getInstance().setStateListener(null);
        InferenceEngine.getInstance().cleanup();
        super.onDestroy();
    }
}
