# Contributing

欢迎 PR / Issue / 新角色分享！

- **提 Issue**：先看 [docs/README.md](docs/README.md) 与 [README.md](README.md)；附上系统、显卡、执行命令、日志片段与 `python main.py doctor` 输出。
- **提 PR**：小步改动，说明动机与验证方式（命令 + 输出）；涉及 `test/say.py` / `test/bench_tts.py` / `scripts/` 的改动请贴 `--dry-run` 或帮助输出。
- **分享新角色**：参考音放 `voices/<名字>/`，附 `README.md` + `meta.json` + `ref.txt`（逐字一致的参考文本），并在 `voices/voices.json` 登记；**必须是你自己的声音或已取得书面授权**，第三方 IP 角色请注明来源且仅限个人学习。
- **不要提交**：`GPT-SoVITS/` 内的源码 / 模型 / 权重、`.venv*`、`data/`、个人干音、临时输出、日志或任何密钥；合成成品只写本地 `output/`（不入库）。