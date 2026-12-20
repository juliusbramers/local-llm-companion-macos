class LocalLlm < Formula
  desc "Standalone Apple Silicon OpenAI-compatible local LLM server over Tailscale"
  homepage "https://github.com/juliusbramers/local-llm-companion-macos"
  url "https://github.com/juliusbramers/local-llm-companion-macos/releases/download/v0.1.0/local-llm-v0.1.0-aarch64-apple-darwin.tar.gz"
  sha256 "REPLACE_WITH_RELEASE_TARBALL_SHA256"
  license "MIT"

  depends_on arch: :arm64
  depends_on :macos

  def install
    bin.install "local-llm"
  end

  def caveats
    <<~EOS
      local-llm targets Apple Silicon (M1+) Macs running macOS 26+ (macOS 26.4+ / 27+ recommended for Splash).

      To complete initial setup (hardware probe, oMLX/Splash runtime, model download, API key, Tailscale, and LaunchAgent):
        local-llm init

      To inspect hardware, Metal working-set limits, and service health at any time:
        local-llm doctor
    EOS
  end

  test do
    assert_match "local-llm", shell_output("#{bin}/local-llm --version")
  end
end
