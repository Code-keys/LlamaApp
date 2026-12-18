# Export for 对外接口 ( Mobile Claude .apk )

## 本机 HTTP API(Claude Messages 格式)

APP 启动时自动拉起前台服务 `ApiServerService`(通知栏常驻),在 `127.0.0.1:8787` 提供
Anthropic Messages API 兼容接口。同一设备上的其他 APP 可直接调用,仅监听回环地址,局域网不可达。
使用前必须先在 eLuma 里加载好 GGUF 模型(未加载时 `/v1/messages` 返回 503)。


<img src="eluma-api-0.png" width="37%" /> <img src="eluma-api-00.png" width="45%" />


### 连接信息

| 项 | 值 |
|---|---|
| Base URL | `http://127.0.0.1:8787` |
| 鉴权 | `x-api-key: <key>` 或 `Authorization: Bearer <key>`,默认 `sk-eluma-local`;在设置里关闭密钥校验或把 key 留空,则不校验(客户端仍可随便带一个 key) |
| 模型名 | `eluma-local`(请求里的 `model` 字段不做校验,原样回显) |
| 修改端口/密钥 | eLuma 右上角 ✔ 设置面板的 **API server** 区域,点 Apply 生效(见下);也可用启动服务的 Intent extra `port` / `api_key` 临时覆盖 |
| 权限 | 调用方 APP 需声明 `android.permission.INTERNET` |
| 明文 HTTP | targetSdk 28+ 的调用方默认禁止明文流量,需在其 `network_security_config` 中放行 `127.0.0.1` |

### 设置面板(✔ → API server)

| 项 | 说明 |
|---|---|
| Enable | 开关 API 服务,关闭后停止前台服务 |
| Port | 1024-65535,默认 8787 |
| Require ANTHROPIC_API_KEY | 关闭则不校验密钥 |
| API key | 默认 `sk-eluma-local`;**可留空,留空等同不校验** |
| Apply | 保存到 SharedPreferences `api`(`enabled` / `port` / `require_key` / `api_key`)并重启服务 |

### 状态面板(≡)

- 首行实时显示引擎状态:`no model`(未加载)/ `loading`(加载中)/ `prepared`(就绪空闲)/ `running`(生成中,聊天与 API 请求都算)。
- API 的每次交互(`API ← prompt`、`API → reply`、`API ✗ error`)带时间戳追加到 History,**不更新 Latest**;提示词/回复超过 2000 字符会截断。

### 端点一览

| 方法 | 路径 | 鉴权 | 说明 |
|---|---|---|---|
| GET | `/health` | 否 | 返回 `{"status":"ok","model_loaded":true/false}` |
| GET | `/v1/models` | 是 | 模型列表(仅 `eluma-local`) |
| POST | `/v1/messages` | 是 | 生成回复。`stream:false` 返回 JSON,`stream:true` 返回 SSE |
| POST | `/v1/messages/count_tokens` | 是 | 粗略估算输入 token(字符数 / 4) |
| OPTIONS | 任意 | 否 | 返回 204 |

### POST /v1/messages 请求字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `messages` | array | 必填。取最后一条 `role=user` 的消息;`content` 可为字符串,或 `[{"type":"text","text":"..."}]` |
| `system` | string / array | 可选。拼在用户消息之前 |
| `max_tokens` | int | 可选,默认 512 |
| `stream` | bool | 可选,默认 false |
| `model` | string | 可选,原样回显 |

其余字段(`temperature`、`tools`、图片块等)被忽略。

### 示例

```bash
adb forward tcp:8787 tcp:8787          # 电脑调试时把端口转发出来;设备内其他 APP 不需要
export K='x-api-key: sk-eluma-local'

# 健康检查
curl http://127.0.0.1:8787/health
 
# 模型列表
curl http://127.0.0.1:8787/v1/models -H "$K"

# 非流式
curl http://127.0.0.1:8787/v1/messages -H "$K" -H 'content-type: application/json' \
  -d '{"model":"eluma-local","max_tokens":128,"messages":[{"role":"user","content":"你好"}]}'

# 流式(SSE)
curl -N http://127.0.0.1:8787/v1/messages -H "$K" -H 'content-type: application/json' \
  -d '{"model":"eluma-local","max_tokens":128,"stream":true,"system":"用中文简短回答","messages":[{"role":"user","content":"介绍一下你自己"}]}'

# token 估算
curl http://127.0.0.1:8787/v1/messages/count_tokens -H "$K" -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}]}'
```


``` bash
annibale:/ $ curl http://127.0.0.1:8787/v1/models -H 'x-api-key: sk-eluma-local'
{
    "data": [{"type":"model","id":"eluma-local","display_name":"eLuma local model","created_at":"2025-01-01T00:00:00Z"}],
    "has_more":false,"first_id":"eluma-local","last_id":"eluma-local"
}
```


非流式响应:

```json
{"id":"msg_...","type":"message","role":"assistant","model":"eluma-local",
 "content":[{"type":"text","text":"你好!"}],
 "stop_reason":"end_turn","stop_sequence":null,
 "usage":{"input_tokens":3,"output_tokens":4}}
```

流式事件顺序:`message_start` → `content_block_start` → `ping` → 多个 `content_block_delta`(`text_delta`)
→ `content_block_stop` → `message_delta`(含 `stop_reason`、`output_tokens`)→ `message_stop`。
`stop_reason` 为 `end_turn`,生成达到 `max_tokens` 时为 `max_tokens`。

### 错误

统一格式 `{"type":"error","error":{"type":"...","message":"..."}}`:

| HTTP | error.type | 原因 |
|---|---|---|
| 400 | `invalid_request_error` | JSON 无效,或 `messages` 里没有 user 文本 |
| 401 | `authentication_error` | 密钥缺失或错误(仅在启用密钥校验时) |
| 404 | `not_found_error` | 路径不存在 |
| 500 | `api_error` | 推理出错 |
| 503 | `api_error` | 尚未加载模型 |

流式响应在开头已发 200,中途出错时以 `event: error` 事件返回。

### 对接 Claude Code / Anthropic SDK

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export ANTHROPIC_API_KEY=sk-eluma-local
```

Java(`HttpURLConnection`)最小调用:

```java
URL u = new URL("http://127.0.0.1:8787/v1/messages");
HttpURLConnection c = (HttpURLConnection) u.openConnection();
c.setRequestMethod("POST");
c.setRequestProperty("x-api-key", "sk-eluma-local");
c.setRequestProperty("content-type", "application/json");
c.setDoOutput(true);
c.getOutputStream().write("{\"max_tokens\":128,\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}]}"
        .getBytes("UTF-8"));
// 读取 c.getInputStream() 即 JSON(流式时为 SSE 文本行)
```

### 限制

- 底层引擎只有一个共享会话(KV cache),所有调用方共用上下文;每次请求只取最后一条 user 消息(加 system),历史由引擎会话记忆。
- 一次只处理一个生成请求,其余排队;客户端断开后,本次生成仍会跑完。
- 不支持 tools、图片、`temperature` 等采样参数。
- Android 12+ 限制后台启动前台服务,服务由 `MainActivity` 启动,需先打开过 eLuma。
