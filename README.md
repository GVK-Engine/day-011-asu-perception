# ASU Campus Perception - When KITTI Meets Arizona

**Vamshikrishna Gadde | MS Robotics and Autonomous Systems, ASU, Dec 2026**

---

## The Real Question

Every AV perception paper trains on KITTI or nuScenes and reports mAP numbers on the same distribution. Nobody asks what happens when you take that trained model somewhere it has never seen.

I filmed 8 scenarios on ASU Tempe campus with my phone, ran a KITTI-trained YOLOv8 detector on the footage, and measured exactly what fails, why it fails, and whether a bigger model fixes it.

The short answer: it does not.

---

## Failure Highlights

![Failure Highlights](failure_highlights.gif)

*Golf cart: 0 detections. Sun glare: classified as sports ball. ASU tram: labeled as train. Arizona bollards: called fire hydrants. Not edge cases. Systematic.*

---

## Germany vs Arizona: Same Detector, Different World

![Domain Shift](germany_vs_asu.gif)

*Left: KITTI Germany, overcast, HDL-64E LiDAR car. Right: ASU Arizona, direct sun, iPhone. Same YOLOv8x model.*

---

## Full Demo Videos

[Detection Demo on All 8 Scenarios](https://drive.google.com/file/d/1Y1hKLwYCygZ6e-bYi_DzgnDSyB1guhob/view)
[Spatial Failure Heatmap](https://drive.google.com/file/d/16MoiJ5gXWdKKqA8d4zYHC7u8CT_ioWtI/view)

---

## Experiment 1: The Vocabulary Gap

![Vocabulary Gap](exp1_vocabulary_gap.png)

COCO has 80 classes. Golf cart is not one of them. ASU tram is not one of them. Arizona bollard is not one of them.

The model does not say unknown. It finds the nearest class and outputs that instead. A golf cart becomes a car. A tram becomes a train. A bollard becomes a fire hydrant.

| Object | Frames | Correct Detections | Substituted As |
|--------|--------|-------------------|----------------|
| Golf Cart | 303 | 0 | car, bus |
| ASU Tram | 336 | 0 | train, bus |
| Arizona Bollard | all | 0 | fire hydrant (442 times) |
| Desert Vegetation | all | 0 | potted plant (242 times) |
| ASU Ledge/Planter | all | 0 | bench (378 times) |

This is not a model failure. It is a vocabulary failure. No amount of COCO training fixes a class that does not exist in COCO.

---

## Experiment 2: Sun Glare Is Not a Model Size Problem

![Glare Analysis](exp2_glare_analysis.png)

Clear conditions averaged 97.4% frame detection rate across 7 scenarios. Sun glare dropped to 40.9%. A 56.5 point collapse from one lighting change.

I then ran YOLOv8x, 68 million parameters, 20 times larger than nano. It scored 40.9%. The nano model scored 42.2%. The larger model performed worse.

```
Clear avg detection rate:   97.4%
Sun glare detection rate:   40.9%
Drop:                       56.5%

YOLOv8n on glare:           42.2%
YOLOv8x on glare:           40.9%   worse
```

More parameters did not help. The failure is in the training distribution. KITTI was filmed in Germany under overcast skies. Arizona direct sun at 10am is a different optical world. No scaling fixes a distribution mismatch.

---

## Experiment 3: Detection Rate vs Distance

![Distance Failure](exp3_distance_failure.png)

Detection rate holds strong up to 40m across all 8 scenarios. The sun glare scenario sits at 40.9% regardless of distance because the failure is optical, not geometric.

---

## Experiment 4: Semantic Misclassification Map

![Misclassification Map](exp4_misclassification.png)

The model is not failing to detect. It is detecting the wrong thing. Every misclassification has a geometric cause.

Fire hydrant maps to bollard because both are short cylindrical objects at road level. Train maps to ASU tram because tram is not in the vocabulary. The dangerous ones are misclassifications that change planner behavior. Lens flare classified as sports ball might be ignored. The same flare classified as a person would cause an emergency stop.

---

## Experiment 5: Model Size Does Not Fix Domain Shift

![Model Comparison](exp5_model_comparison.png)

| Scenario | YOLOv8n | YOLOv8x | Change |
|----------|---------|---------|--------|
| Golf Cart | 68.0% | 97.0% | +29.0% |
| Cycles and Cars | 100% | 100% | same |
| MU Multi People | 100% | 100% | same |
| Ped Slow Walking | 71.9% | 84.6% | +12.7% |
| Ped Cross Cars | 98.4% | 100% | +1.6% |
| Sun Glare | 42.2% | 40.9% | -1.3% |
| Truck and Bus | 99.7% | 100% | same |
| Vid with Tram | 99.1% | 100% | same |

Large model helped on object-size failures. It made glare worse. You cannot scale your way out of a distribution mismatch. The model needs Arizona data, not more parameters.

---

## What I Filmed

```
CART AND SLOW WALK     61s  303 frames  golf cart scenario
CYCLES AND CARS        63s  316 frames  cyclists and traffic
MU MULTI PEOPLE        60s  302 frames  dense pedestrian crowd
PED AND SLOW WALKING   66s  331 frames  pedestrians at range
PED CROSS AND CARS     64s  319 frames  crossing behavior
SUN GLARE              61s  303 frames  direct Arizona sun
TRUCK AND BUS          71s  355 frames  large vehicles
VID WITH TRAM          67s  336 frames  ASU Valley Metro tram

Total: 8 videos, 856 MB, 2,565 frames at 5 FPS
```

---

## Detection Pipeline

```
Frame extraction:   5 FPS from 30 FPS footage
Model:              YOLOv8x (primary), YOLOv8n (comparison)
Confidence:         0.25 threshold
Distance est:       similar triangles
                    distance = (real_height x focal_length) / pixel_height
                    iPhone focal length estimated at 1050px
Frames processed:   2,565 across 8 scenarios
```

---

## What I Learned

Vocabulary failures are invisible until you look at what the model actually predicts. Running YOLO on a golf cart and seeing it output "car" with 0.87 confidence makes the failure mode concrete in a way no paper ever communicates. The model is not confused. It is confidently wrong.

The glare finding surprised me more than the vocabulary gap. I expected a 68M parameter model to handle lighting better than a 3.2M one. It did not. That result forced me to think clearly about what more parameters actually buy you. They buy you better generalization within the training distribution. They do not buy you generalization outside of it.

Filming the data yourself changes how you think about dataset bias. Walking around ASU at 10am in June and pointing a phone at a golf cart, I understood immediately why no AV dataset includes Arizona infrastructure. Nobody building KITTI or nuScenes was in Tempe. That absence in the data is a production deployment risk, not an academic curiosity.

---

## Connection to the Series

```
Domain shift:  58.4% detection drop KITTI to nuScenes
        Root cause: sensor density, not scene

ASU campus perception: KITTI to ASU campus
        Root causes: vocabulary gap, lighting distribution,
        infrastructure appearance, camera perspective
        The sensor was fine. Everything else changed.
```

---

## Run It

```bash
git clone https://github.com/GVK-Engine/day-011-asu-perception
cd day-011-asu-perception
pip install -r requirements.txt

py -3.11 extract_frames.py
py -3.11 detect_asu.py
py -3.11 analyze_failures.py
py -3.11 visualize.py
```

---

## Stack

`Python 3.11` `PyTorch 2.6` `YOLOv8` `Ultralytics` `OpenCV` `NumPy` `Matplotlib` `imageio` `COCO` `KITTI`
