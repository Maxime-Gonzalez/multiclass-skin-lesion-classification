// Test-set results from the Stage 2 report (1,502 images, lesion-grouped split).
export const MODEL_INFO = {
  resnet50: { name: "ResNet50", type: "CNN, residual blocks", params: "23.5 M", macroF1: 0.702, melRecall: 0.516 },
  efficientnet_b0: { name: "EfficientNet-B0", type: "CNN, MBConv blocks", params: "4.0 M", macroF1: 0.689, melRecall: 0.677 },
  vit_b_16: { name: "ViT-B/16", type: "Transformer, 16×16 patches", params: "85.8 M", macroF1: 0.700, melRecall: 0.465 },
};

export const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const MAX_MB = 10;
