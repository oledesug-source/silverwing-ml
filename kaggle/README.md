# Kaggle kernel: SW-R10.2 Qwen GPU profile

Kernel slug: `sw10-qwen-gpu-profile` (full id `<KAGGLE_USERNAME>/sw10-qwen-gpu-profile`).

The slug identifies which notebook Kaggle runs. Kaggle reads `kernel-metadata.json` in this folder:
- `code_file` points at `sw10_qwen_gpu_profile.ipynb`;
- `enable_gpu: true` gives a GPU accelerator;
- `enable_internet: true` is required, because the notebook downloads the model from huggingface.co;
- `is_private: true` keeps the kernel private to your account.

## Before pushing
1. Replace `<KAGGLE_USERNAME>` in `kernel-metadata.json` with your Kaggle username.
2. Set `REVISION` in the notebook's parameters cell to the 40-character commit SHA from the Hugging Face model page.
3. Install the Kaggle CLI and authenticate it on your own machine (`kaggle` reads your local `~/.kaggle/kaggle.json`). Do not paste the API key into chat or commit it.

## Push and run
```bash
pip install kaggle
kaggle kernels push -p kaggle/
kaggle kernels status <KAGGLE_USERNAME>/sw10-qwen-gpu-profile
kaggle kernels output <KAGGLE_USERNAME>/sw10-qwen-gpu-profile -p incoming/kaggle-profile/
```
The output step downloads the files the notebook writes (`sw10_gpu_profile.json`, `manifest.json`). Upload them to the workspace so they can be verified.

Nothing here has been pushed or run. The notebook has not executed.
