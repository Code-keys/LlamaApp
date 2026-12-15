package com.lamma.vulkan;

import android.net.Uri;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.widget.Button;
import android.widget.EditText;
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

    private boolean isModelReady = false;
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

        LinearLayoutManager lm = new LinearLayoutManager(this);
        lm.setStackFromEnd(true);
        messagesRv.setLayoutManager(lm);
        adapter = new MessageAdapter(messages);
        messagesRv.setAdapter(adapter);

        // Initialize the llama.cpp backend (Vulkan registers itself).
        io.execute(() -> {
            InferenceEngine.getInstance().initialize();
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

            statusTv.post(() -> statusTv.setText("Loading model (CPU)...\n" + outFile.getName()));
            boolean ok = InferenceEngine.getInstance().loadModel(outFile.getAbsolutePath());

            runOnUiThread(() -> {
                if (ok) {
                    isModelReady = true;
                    statusTv.setText("Model ready: " + outFile.getName()
                            + "\n" + InferenceEngine.getInstance().systemInfo());
                    userInputEt.setEnabled(true);
                    userInputEt.setHint("Type and send a message");
                    sendBtn.setText("Send");
                    sendBtn.setEnabled(true);
                } else {
                    statusTv.setText("Failed to load model:\n" + outFile.getAbsolutePath());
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

        InferenceEngine.getInstance().generateReply(userMsg, 1024, new InferenceEngine.ReplyListener() {
            @Override
            public void onComplete(String reply) {
                runOnUiThread(() -> {
                    int idx = messages.size() - 1;
                    lastAssistant.append(reply);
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
