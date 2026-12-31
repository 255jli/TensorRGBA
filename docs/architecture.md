# Architecture notes

## MNIST digit generator

MLP:

```
noise (128) + one-hot (10) → 256 → 512 → 1024 → 784
```

Activation: ReLU + final Sigmoid.

Simple, fast, and easy to understand. Good first example.

## CIFAR-10 airplane and ship generator

Conditional DCGAN:

```
noise (128) + one-hot (2) → 2048 → 128×4×4 → 64×8×8 → 32×16×16 → RGB 32×32
```

Uses ConvTranspose2d and BatchNorm. The discriminator is used only during training. The PNG stores generator weights and BatchNorm statistics.

## MNIST classifier

MLP:

```
784 → 256 → 128 → 10
```

Shows the opposite direction of the generators: image → class probabilities. The browser demo lets you draw a digit and run the network.

## Separate PNG formats

The existing examples use a model-specific `TRGBA001` header followed by
float32 or quantized int8 parameters. Their JavaScript implementations know
the architecture and parameter order. These demo PNGs are not generic file
containers.

The general-purpose packer uses a separate `trGB` PNG chunk containing a
versioned metadata record, original byte length, filename, pixel layout, and
SHA-256. Version 2 supports Morton and row-major placement; readers treat
version 1 as Morton. Original bytes are carried in RGBA pixels in `IDAT`. The
encoder chooses among standard PNG filters per row before DEFLATE compression.
Layout and filtering preserve bytes and do not define how to execute them.

The browser packer caps input at 50 MiB and decoded pixel data at 64 MiB. The
50 MiB cap is a conservative policy, not a benchmark-derived memory guarantee:
power-of-two image dimensions can make a 50 MiB file occupy a 4096 × 4096
image (64 MiB of RGBA pixels), in addition to the source, compressed PNG, and
temporary buffers that may coexist in memory.

The current ESP32 sketch reads a previously extracted raw float32 file. It
does not decode the generic PNG container or run a model. Bounded-memory PNG
streaming on constrained devices is a possible future direction, not a current
feature.
