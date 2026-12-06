# Flickr8k Image Captioning Dataset (Task C3)

## Source & Description
Flickr8k (Hodosh et al., 2013) is a benchmark image captioning dataset pairing 8,000+ everyday photographs with 5 independent human-authored English captions per image.

- **Kaggle Dataset**: [adityajn105/flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k)
- **Hugging Face Mirror**: [jxie/flickr8k](https://huggingface.co/datasets/jxie/flickr8k)

## Dataset Specifications
- **Instances**: 8,000 images × 5 captions each (40,000 captions in `jxie/flickr8k`; 8,091 images / 40,455 captions in the original archive).
- **Image-Level Split**:
  - `train`: 6,000 images (30,000 captions)
  - `validation`: 1,000 images (5,000 captions)
  - `test`: 1,000 images (5,000 captions)
  - Splitting strictly by image guarantees zero image leakage across splits.

## How to Load
Either download from Kaggle (`kaggle datasets download -d adityajn105/flickr8k`) into `C3_Image_Captioning/data/` or stream/cache directly via Hugging Face `datasets`:
```python
from datasets import load_dataset
flickr = load_dataset("jxie/flickr8k")
```
In accordance with `.gitignore`, raw image files and cached CNN features are excluded from Git tracking.
