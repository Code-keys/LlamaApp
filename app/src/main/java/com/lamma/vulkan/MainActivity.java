package com.lamma.vulkan;

import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.provider.OpenableColumns;
import android.view.MotionEvent;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.RadioGroup;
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
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * A minimal CPU-inference llama.cpp chat app (pure Java).
 *
 * Flow: pick a GGUF -> (copy to app storage + load on Vulkan GPU) ->
 * type a message -> "process输入" -> show the complete reply in the chat list at once.
 */
public class MainActivity extends AppCompatActivity {

    private TextView statusTv;
    private RecyclerView messagesRv;
    private EditText userInputEt;
    private Button sendBtn;
    private RadioGroup backendGroup;
    private View settingsPanel;
    private View settingsBall;
    private EditText maxTokensEt;

    private boolean isModelReady = false;
    private String selectedBackend = "cpu";
    private String currentModelPath;
    private final List<Message> messages = new ArrayList<>();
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

        statusTv = findViewById(R.id.status);
        messagesRv = findViewById(R.id.messages);
        userInputEt = findViewById(R.id.user_input);
        sendBtn = findViewById(R.id.send_btn);
        backendGroup = findViewById(R.id.backend_group);
        settingsPanel = findViewById(R.id.settings_panel);
        settingsBall = findViewById(R.id.settings_ball);
        maxTokensEt = findViewById(R.id.max_tokens);

        setupSettingsBall();

        backendGroup.setOnCheckedChangeListener((group, checkedId) -> {
            String backend = checkedId == R.id.backend_vulkan ? "vulkan"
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

        // Initialize the llama.cpp backend (Vulkan registers itself).
        io.execute(() -> {
            String initinfo = InferenceEngine.getInstance().initialize();
            runOnUiThread(() -> statusTv.setText("Backend: " + initinfo + "\nPick a GGUF model to begin."));

            String info = InferenceEngine.getInstance().systemInfo();
            runOnUiThread(() -> statusTv.setText("Backend: " + info + "\nPick a GGUF model to begin."));
        });

        sendBtn.setOnClickListener(v -> {
            if (isModelReady) {
                handleUserInput();
            } else {
                openModel.launch(new String[]{"*/*"});
            }
        });
    }

    /** Make the settings ball draggable; a tap (no drag) toggles the settings panel. */
    private void setupSettingsBall() {
        settingsBall.setOnTouchListener(new View.OnTouchListener() {
            private float downRawX, downRawY;
            private float lastRawX, lastRawY;
            private boolean dragging = false;

            @Override
            public boolean onTouch(View v, MotionEvent e) {
                switch (e.getActionMasked()) {
                    case MotionEvent.ACTION_DOWN:
                        downRawX = lastRawX = e.getRawX();
                        downRawY = lastRawY = e.getRawY();
                        dragging = false;
                        return true;
                    case MotionEvent.ACTION_MOVE: {
                        float rawX = e.getRawX();
                        float rawY = e.getRawY();
                        if (!dragging && (Math.abs(rawX - downRawX) > 12 || Math.abs(rawY - downRawY) > 12)) {
                            dragging = true;
                        }
                        if (dragging) {
                            v.setX(v.getX() + (rawX - lastRawX));
                            v.setY(v.getY() + (rawY - lastRawY));
                        }
                        lastRawX = rawX;
                        lastRawY = rawY;
                        return true;
                    }
                    case MotionEvent.ACTION_UP:
                    case MotionEvent.ACTION_CANCEL:
                        if (!dragging) {
                            toggleSettingsPanel();
                        }
                        return true;
                }
                return false;
            }
        });
    }

    private void toggleSettingsPanel() {
        if (settingsPanel.getVisibility() == View.VISIBLE) {
            settingsPanel.animate()
                    .scaleX(0f).scaleY(0f).setDuration(150)
                    .withEndAction(() -> settingsPanel.setVisibility(View.GONE))
                    .start();
        } else {
            settingsPanel.setVisibility(View.VISIBLE);
            settingsPanel.setScaleX(0f);
            settingsPanel.setScaleY(0f);
            settingsPanel.setPivotX(settingsPanel.getWidth());
            settingsPanel.setPivotY(settingsPanel.getHeight());
            settingsPanel.animate().scaleX(1f).scaleY(1f).setDuration(150).start();
        }
    }

    private void importModel(Uri uri) {
        sendBtn.setEnabled(false);
        userInputEt.setHint("Importing model...");
        statusTv.setText("Importing model from:\n" + uri);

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

    private void loadModel(String path) {
        sendBtn.setEnabled(false);
        userInputEt.setEnabled(false);
        isModelReady = false;
        backendGroup.setEnabled(false);
        statusTv.setText("Loading model (" + selectedBackend + ")...\n" + path);

        io.execute(() -> {
            boolean ok = InferenceEngine.getInstance().loadModel(path, selectedBackend);

            runOnUiThread(() -> {
                backendGroup.setEnabled(true);
                if (ok) {
                    isModelReady = true;
                    statusTv.setText("Model ready: " + new File(path).getName()
                            + "\n" + InferenceEngine.getInstance().systemInfo());
                    userInputEt.setEnabled(true);
                    userInputEt.setHint("Type and send a message");
                    sendBtn.setText("Send");
                    sendBtn.setEnabled(true);
                } else {
                    statusTv.setText("Failed to load model:\n" + path);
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
                runOnUiThread(() -> {
                    statusTv.setText("Error: " + t);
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
            runOnUiThread(() -> statusTv.setText("Copy failed: " + e));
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
        InferenceEngine.getInstance().cleanup();
        super.onDestroy();
    }
}
