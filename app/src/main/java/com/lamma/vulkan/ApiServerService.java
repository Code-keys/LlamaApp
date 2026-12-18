package com.lamma.vulkan;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.os.IBinder;
import android.util.Log;

/**
 * Foreground service hosting {@link ClaudeApiServer} on 127.0.0.1.
 * Settings come from SharedPreferences "api": enabled, port (8787), require_key (true), api_key
 * (sk-eluma-local). Empty key or require_key=false disables auth. Intent extras "port"/"api_key" override.
 */
public class ApiServerService extends Service {

    public static final int DEFAULT_PORT = 8787;
    public static final String DEFAULT_API_KEY = "sk-eluma-local";
    private static final String CHANNEL = "eluma_api";
    private static final String TAG = "LammaVulkan";

    private ClaudeApiServer server;

    public static final String PREFS = "api";

    /** Start (or restart with the saved settings) the service, unless disabled in settings. */
    public static void start(Context ctx) {
        if (!ctx.getSharedPreferences(PREFS, MODE_PRIVATE).getBoolean("enabled", true)) {
            ctx.stopService(new Intent(ctx, ApiServerService.class));
            return;
        }
        ctx.startForegroundService(new Intent(ctx, ApiServerService.class));
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        int port = prefs.getInt("port", DEFAULT_PORT);
        // Auth is on only when "require_key" is set AND the key is non-empty.
        String key = prefs.getBoolean("require_key", true)
                ? prefs.getString("api_key", DEFAULT_API_KEY) : "";
        if (intent != null) {
            port = intent.getIntExtra("port", port);
            String k = intent.getStringExtra("api_key");
            if (k != null) key = k;
        }

        NotificationManager nm = getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel(CHANNEL, "eLuma API", NotificationManager.IMPORTANCE_LOW));
        Notification n = new Notification.Builder(this, CHANNEL)
                .setContentTitle("eLuma API server")
                .setContentText("http://127.0.0.1:" + port + (key.isEmpty() ? "  (no key)" : "  (key required)"))
                .setSmallIcon(R.drawable.e_luma)
                .setOngoing(true)
                .build();
        startForeground(1, n);

        if (server != null) { // restart with new settings
            server.stop();
            server = null;
        }
        {
            try {
                server = new ClaudeApiServer(port, key);
                server.start();
                Log.i(TAG, "API server listening on 127.0.0.1:" + port);
            } catch (Exception e) {
                Log.e(TAG, "API server failed to start", e);
                server = null;
                stopSelf();
            }
        }
        return START_STICKY;
    }

    @Override
    public void onDestroy() {
        if (server != null) server.stop();
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
