# Environments

Initialize the four simulator-fork submodules:

```bash
git submodule update --init --recursive
```

Follow each submodule's README to install dependencies and assets. For RoboDojo, also run:

```bash
python environments/robodojo/scripts/install_amam_overlay.py
```

Repository URLs and commits are listed in [versions.json](versions.json).
