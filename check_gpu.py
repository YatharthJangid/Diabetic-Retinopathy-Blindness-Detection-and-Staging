import tensorflow as tf
import sys

print(f"Python: {sys.version}")
print(f"TensorFlow: {tf.__version__}")

gpus = tf.config.list_physical_devices("GPU")
print(f"GPUs: {len(gpus)} detected")
for g in gpus:
    d = tf.config.experimental.get_device_details(g)
    print(f"  -> {d.get('device_name', g.name)}")

if not gpus:
    print("  No GPU detected! Check nvidia-smi and CUDA installation.")
else:
    print("GPU is ready for training!")
