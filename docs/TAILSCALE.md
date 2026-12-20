# Tailscale Networking & Out-of-the-Box Experience

## 1. What Works Out of the Box on a Stock Tailscale Setup

Suppose you install Tailscale on two machines (your inference Mac and another Mac, Linux box, or server) and sign into the same personal Tailscale account **without editing any ACLs or Tailscale settings**:

| Capability | Stock Tailscale Default | Impact on `local-llm` |
|---|---|---|
| **Device-to-device TCP** | **Allowed by default** (`src: ["*"] → dst: ["*:*"]`) | Another machine on your tailnet can reach your Mac immediately with zero ACL edits. *(Note: if a device uses Tailscale tags under a custom `autogroup:self` policy, you will need a tailnet grant.)* |
| **WireGuard encryption** | **Always on** between peers | Even plain HTTP over a `100.x.y.z` Tailscale IP is end-to-end encrypted in transit across the tailnet. |
| **MagicDNS** | **Enabled by default** (tailnets created since Oct 2022) | Devices resolve cleanly by hostname (`mac-studio.tailnet-name.ts.net`). |
| **HTTPS Certificates (`tailscale serve`)** | **Often enabled on new tailnets; may require one-time approval on older tailnets** | If already enabled → **zero clicks**. If disabled → `tailscale serve` prints a direct approval URL (`https://login.tailscale.com/f/serve?node=...`) that enables HTTPS once for the entire tailnet. |

---

## 2. Two Supported Tailscale Transports

`local-llm` never exposes your server on `0.0.0.0` (LAN) and **never** enables Tailscale Funnel (public internet). It offers two tailnet-only transports:

### Option 1 (Default): Tailscale Serve HTTPS (`--transport serve-https`)
- Gateway listens strictly on `127.0.0.1:8787`.
- `local-llm` runs:
  ```sh
  tailscale serve --bg --https=443 http://127.0.0.1:8787
  ```
- **Client Base URL:** `https://<mac-name>.<tailnet>.ts.net/v1`
- **Why it's the default:**
  - Real trusted HTTPS certificates provisioned and renewed automatically by Tailscale.
  - Works seamlessly with every strict HTTPS client (and avoids mixed-content/cleartext restrictions).
  - Persists automatically across reboots and Tailscale reconnects (`--bg`).
  - Once HTTPS is enabled once on your tailnet, every additional Mac is **zero-click**.
- **If HTTPS isn't enabled yet on your tailnet:** `local-llm` detects missing `Self.CapMap["https"]` in `tailscale status --json`, streams the exact Tailscale approval URL right in your terminal, waits for confirmation, and verifies the route automatically.

### Option 2 (Guaranteed Zero Admin Console Clicks): Tailnet Direct HTTP (`--transport tailnet-http`)
- Gateway binds strictly to your Mac's Tailscale IPv4 from `tailscale ip -4` (e.g., `100.82.14.9:8787`).
- **Client Base URL:** `http://100.82.14.9:8787/v1` (or `http://<mac-name>:8787/v1` via MagicDNS)
- **Why it exists:**
  - Works on **100% of stock personal tailnets with ZERO Tailscale Admin Console changes**, even if HTTPS certificates are disabled.
  - Still WireGuard-encrypted peer-to-peer and protected by your `Authorization: Bearer sk-local-...` API key.
  - Supported by OpenAI Python/Node SDKs, Hermes Agent, OpenCode, Continue, Cline, and `curl`.
- **Trade-off:** Application sees HTTP (not HTTPS), and `local-llm` retries binding automatically if Tailscale starts after boot or sleep/wake.

---

## 3. Automatic Tailscale Detection on macOS

`local-llm` automatically discovers Tailscale across every macOS installation style without requiring manual shell aliases:
1. `command -v tailscale` (Standalone launcher `/usr/local/bin/tailscale` or Homebrew `/opt/homebrew/bin/tailscale`)
2. `/Applications/Tailscale.app/Contents/MacOS/Tailscale` (App Store & Standalone GUI app — invoked with `TAILSCALE_BE_CLI=1`)
3. `~/Applications/Tailscale.app/Contents/MacOS/Tailscale`

If Tailscale is **not installed** or **not signed in** (`BackendState != "Running"`):
- `local-llm` clearly informs you and prints the install link / `brew install --cask tailscale` command (or `AuthURL` if `NeedsLogin`).
- Local inference on `http://127.0.0.1:8787/v1` still works immediately; you can enable Tailscale anytime later with `local-llm tailscale enable`.

---

## 4. Security Model & Single API Key

- **One active API key at a time:** Created during `local-llm init` (format `sk-local-<id>-<32-byte-base64url>`). Shown **once**; only its SHA-256 hash is saved in `auth.json` (`0600`).
- **Instant rotation:** `local-llm key rotate` generates a new key, updates `auth.json`, and immediately swaps the active hash in the running gateway over `run/control.sock` — cutting off the old key instantly with **zero model reload**.
- **Strict surface area:** Only `/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, and minimal `/health` are reachable. oMLX's `/admin/*` and internal port `8788` stay strictly on loopback behind internal credentials.
- **Note on cloud-relayed clients:** Clients whose BYOK requests route through a vendor's cloud servers (e.g., Cursor native BYOK) cannot reach a private tailnet URL. Direct-connection clients (Hermes Agent, OpenCode, Continue, Cline, OpenAI SDKs, `curl`, tailnet-connected mobile apps) work natively.

---

## 5. Connecting Any OpenAI-Compatible Client

```sh
# Quick check from another machine on your tailnet:
curl --fail-with-body \
  -H "Authorization: Bearer $LOCAL_LLM_API_KEY" \
  https://<mac-name>.<tailnet>.ts.net/v1/models
```

- **Base URL:** `https://<mac-name>.<tailnet>.ts.net/v1` *(or `http://100.x.y.z:8787/v1` in `tailnet-http` mode)*
- **API Key:** Your `sk-local-...` key from `local-llm init` or `local-llm key rotate`
- **Model ID:** Exact ID returned by `GET /v1/models` (e.g. `qwen4-35b-a3b`)
- **Client Timeout Tip:** For cold 64K–128K prompts, increase your client's HTTP header/request timeout to at least `300–600s` (official OpenAI SDKs default to 10 minutes; some coding clients default lower).
