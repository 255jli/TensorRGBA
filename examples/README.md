# Examples

Model-specific demos using the legacy `TRGBA001` weight format. These are
separate from the general-purpose `trGB` file container in `packer/`.

| Example | Description | Status |
|---------|-------------|--------|
| `mnist/` | Handwritten digit generator | Ready |
| `cifar10/` | Conditional RGB GAN (airplane / ship) | Ready |
| `classifier/` | MNIST digit classifier (draw → predict) | Ready |

Each example is self-contained:

```
examples/<name>/
  train/
  web/
  README.md
```

The examples share a model-weight header, float32/int8 export, and pure
JavaScript PNG decoder. Their PNG files are not arbitrary-file `trGB`
containers and cannot be used with the generic file packer interchangeably.
