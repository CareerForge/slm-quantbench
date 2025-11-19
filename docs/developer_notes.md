
# Developer notes

- Keep I/O stable: all session and metric files include JSON-friendly dicts and should be versioned if schemas change.
- Heavy runtime integrations (HF, llama.cpp) are deliberately stubbed to keep CI lightweight. Implementations should live in adapters and be feature-flagged.
- For large output (logits), make logging opt-in to avoid storage blow-up.
- Use the plugin registry for community contributions to metrics and runtimes.
