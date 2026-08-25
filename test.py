# Install everything (run once). On Colab, put a "!" in front of pip.
# !pip install transformers datasets peft trl bitsandbytes accelerate

# Now check what hardware you have:
import torch

print("PyTorch version:", torch.__version__)
print("GPU available? ", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU name:      ", torch.cuda.get_device_name(0))
else:
    print("No GPU found. Small demos still work on CPU (slowly).")
    print("Tip: use Google Colab and pick Runtime -> Change runtime type -> GPU.")