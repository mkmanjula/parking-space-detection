# Parking Space Detection

For every parking space in a camera photo, decide: **empty or occupied?** (car / no car)

Built for the Computer Vision course (597) at Concordia University of Edmonton by **Manjula Kumari** and **Munmun**.

The main model is a **small CNN that I designed and trained from scratch**. It is compared with
**transfer learning** (ResNet18 pre-trained on ImageNet), both frozen and fine-tuned.

---

## The idea

Drivers waste time looking for free parking. A fixed camera over the lot can check every space and send the
number of free spaces to a sign or a website.

```
Camera photo
   → Cut out each parking space (a small "patch")
   → Pre-process: resize to 64×64, scale pixels to 0–1
   → CNN: 0 = empty, 1 = occupied
   → Count free and occupied spaces
   → IoT message (MQTT, JSON) → sign / website
```

The camera never moves, so the position of each space is marked **once**, when the camera is installed.
The model only checks these marked spaces. It does not search the whole photo for cars, so cars outside
the marked spaces (for example, far back rows or driving lanes) get no box.

---

## Dataset

**PKLot** (Almeida et al., 2015), Roboflow Universe copy, licence CC BY 4.0.

- Roboflow copy I used: https://universe.roboflow.com/sagitova-aliya/pklot-qesrf
- Original PKLot page: https://web.inf.ufpr.br/vri/databases/parking-lot-database/
- Colour photos from fixed high cameras, two lots in Brazil, taken 2012–2013, 416 × 416 px.
- **2 classes:** empty (0), occupied (1).

I took 740 photos and cut out every labelled parking space:

| | Train | Validation | Test | Total |
|---|---|---|---|---|
| Photos used | 500 | 120 | 120 | 740 |
| Parking spaces (patches) | 28,520 | 6,948 | 6,780 | **42,248** |
| Empty (0) | 15,689 | 3,660 | 3,333 | 22,682 |
| Occupied (1) | 12,831 | 3,288 | 3,447 | 19,566 |

The classes are nearly balanced (46% occupied), so accuracy is a fair measure.
Patches are small: median 18 × 32 px.

### Pre-processing

- **Resize** every patch to 64 × 64 (128 × 128 for ResNet18). A CNN needs every input to be the same size.
- **Normalise** pixels from 0–255 to 0–1 (ResNet18: ImageNet mean and standard deviation).
- **Augment** (training only): random brightness (sun, shadow, rain) and random horizontal flips.

---

## Models

### A. My own CNN (from scratch)

| Layer | Output size |
|---|---|
| Input patch | 3 × 64 × 64 |
| Conv 3×3 (16) + BatchNorm + ReLU + MaxPool | 16 × 32 × 32 |
| Conv 3×3 (32) + BatchNorm + ReLU + MaxPool | 32 × 16 × 16 |
| Conv 3×3 (64) + BatchNorm + ReLU + MaxPool | 64 × 8 × 8 |
| Flatten + Dropout 0.3 | 4,096 |
| Linear + ReLU | 64 |
| Linear (output) | 2 |

286,146 parameters, all trained. Cross-entropy loss, Adam (lr 0.001), batch 128, 10 epochs.

### B. ResNet18 frozen (transfer learning)

ResNet18 pre-trained on ImageNet. The whole backbone is frozen; only a new last layer (2 outputs, 1,026 numbers)
is trained. 5 epochs, lr 0.001.

### C. ResNet18 fine-tuned (transfer learning)

Same as B, but the last block (`layer4`) is unfrozen too, so it can adapt to parking patches.
8.4 M of 11.2 M parameters trained. 5 epochs, smaller lr 0.0001.

---

## Results (6,780 test spaces the models never saw)

| | A: My CNN | B: ResNet18 frozen | C: ResNet18 fine-tuned |
|---|---|---|---|
| Accuracy | 94.9% | 92.5% | **95.6%** |
| Precision | 91.2% | 88.5% | 92.6% |
| Recall | 99.5% | 97.9% | 99.2% |
| F1 | 0.952 | 0.930 | **0.958** |
| Parameters | **286,146** | 11,177,538 | 11,177,538 |
| Parameters trained | 286,146 | 1,026 | 8,394,754 |
| Training time (T4 GPU) | **61 s** | 175 s | 197 s |
| Time per space | **0.03 ms** | 0.43 ms | 0.42 ms |

**Mistakes:** most errors are empty spaces called occupied (My CNN: 331 empty → occupied, only 18 cars missed).
For drivers this is the safer mistake.

### What this shows

- **Fine-tuned transfer learning wins, but only by 0.7 points.**
- **My CNN is 39× smaller and about 14× faster**, so it is the practical choice for a small device next to the camera.
- **Frozen ResNet18 is last.** It can only change its last layer, and its ImageNet features come from sharp everyday
  photos, not tiny blurry parking patches. With 28,520 training patches there is enough data for a small CNN
  to learn the task by itself.

---

## IoT design

```
Camera → small computer (e.g. Raspberry Pi) running my CNN (~1 MB) → MQTT → sign / website
```

Example message:

```json
{
  "free_spaces": 31,
  "occupied_spaces": 69,
  "occupancy_rate": 0.69
}
```

Only numbers are sent, not video: low bandwidth and better privacy.

---

## Earlier work (before instructor feedback)

Before the feedback, I used **YOLOv8** (a ready-made detector) on the same PKLot data. The notebook is
`notebooks/parking_space_detection_yolo.ipynb` and the pictures are in `results/`.

| Method | Result |
|---|---|
| YOLOv8n detection | mAP50 0.992 on 988 test photos, 11.8 ms per photo |
| YOLOv8n-cls classification | accuracy 0.978 |
| YOLOv8n-seg segmentation (dataset *parking space 3*, CC BY 4.0) | mask mAP50 0.905 |
| Perspective transformation (OpenCV) | slanted view turned into a top-down view |

Because the camera is fixed and the space positions are known, a simple binary classifier (car / no car) is enough,
so the final project uses my own CNN instead of YOLO.

---

## Limitations

- PKLot photos are from 2012–2013, two lots in Brazil, daytime only, no snow.
- Space positions must be marked once per camera.
- Straight boxes overlap a little on slanted spaces.
- Tested on PKLot only, not yet on a brand-new parking lot.

## Next steps

- Test on newer datasets: [MetaPKLot](https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset) and [CNRPark-EXT](http://cnrpark.it/).
- Add local photos, including Alberta winter.
- Use rotated boxes that follow slanted spaces.
- Run the CNN on a real Raspberry Pi.

---

## How to run (Google Colab)

1. **Runtime → Change runtime type → T4 GPU.**
2. Add your Roboflow API key in Colab **Secrets** (🔑) with the name `ROBOFLOW_API_KEY` and turn on notebook access.
   Never paste the key into the notebook.
3. **Train and compare:** open `notebooks/parking_cnn_vs_transfer.ipynb` and run all cells (about 10 minutes).
4. **Live demo:** open `notebooks/live_demo_cnn.ipynb`, upload `parking_cnn.pt` in Cell 2, then click Cell 4
   to check a random test photo (green = empty, red = occupied).

## Files

```
notebooks/parking_cnn_vs_transfer.ipynb       my CNN vs ResNet18 frozen vs fine-tuned (main work)
notebooks/live_demo_cnn.ipynb                 live demo with my trained CNN
notebooks/parking_space_detection_yolo.ipynb  earlier YOLO work
parking_cnn.pt                                my trained CNN (1.2 MB)
Parking_Space_Detection_CNN.pptx              final presentation
results/                                      pictures from the earlier YOLO work
```

## Sources

- Almeida, P. et al. (2015). *PKLot – A robust dataset for parking lot classification.* Expert Systems with Applications, 42(11).
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition* (ResNet). https://arxiv.org/abs/1512.03385
- PyTorch / torchvision ResNet18: https://pytorch.org/vision/stable/models/resnet.html
- Ultralytics YOLOv8: https://docs.ultralytics.com

## Tools

Python, PyTorch, torchvision, OpenCV, Roboflow, Google Colab (T4 GPU), Matplotlib, Ultralytics YOLOv8 (earlier work).
