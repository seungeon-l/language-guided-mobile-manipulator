# Language-Guided Mobile Manipulator

A mobile robot that carries out spoken commands such as *"Switch the cube in the bird zone and the cube in the horse zone."* It scans the room, asks an LLM for a plan, checks that plan, then drives and grasps on its own. Built on a JetRover (mecanum base, 5-DoF arm, wrist camera, LiDAR) with ROS 2 Humble.

## Demo

| Scanning the three zones | Docking at a table with LiDAR |
| --- | --- |
| ![The robot visiting all three zones and avoiding an obstacle](docs/scan-tour.gif) | ![The robot aligning with the zone walls and stopping at the table](docs/docking.gif) |

![Grasping a cube with YOLO, PnP and IK](https://github.com/user-attachments/assets/1258ab19-1eb0-4e94-a32f-8df7f7b1cfe6)

*Grasping: YOLO finds the cube's corners, PnP turns them into a 3D position, and IK moves the gripper there. (2x speedup)*

## Highlights

- **Natural language commands carried out on the real robot.** Tests such as *"Switch the red and blue cubes"* were completed successfully
- **Cubes grasped at varying positions, not one fixed spot.** YOLO and PnP locate the cube on the table before each grasp, so it does not need to be placed precisely
- **All 84 objects found with no false detections** in 74 held-out test images, using a YOLOv8s-pose model fine-tuned on 736 labelled photos
- **4.9 px median corner error**, about 4% of the cube's size in the image, which is what turns a 2D detection into a 3D grasp target
- **Reliable localization on a SLAM map.** The robot kept track of its position while driving to all three zones and around an obstacle. The map was built with the SLAM code provided by the course

## How it works

```mermaid
flowchart LR
    V[Voice command<br>Whisper] --> P
    subgraph Scan
        N[Visit 3 zones<br>Nav2 + LiDAR] --> S[SIFT<br>wall picture]
        N --> Y[YOLOv8-pose<br>cube / button / hole]
    end
    S --> W[World state<br>JSON]
    Y --> W
    W --> P[Gemini<br>action plan]
    P --> C{Plan<br>checker}
    C -->|error| P
    C -->|valid| E[Execute<br>7 actions]
    classDef own fill:#6D5140,color:#fff,stroke:#6D5140
    class Y own
```

The dark box is the fine-tuned model.

![The arena: three zones with a wall picture and a table each, and an obstacle](docs/arena.jpg)

*The arena. Each zone has a wall picture and a table. Pictures, cubes, the button, the hole and the obstacle are placed at random.*

- **The LLM only chooses the order of actions.** It never outputs coordinates or motor commands. Each of the 7 actions is a fixed routine, and driving and grasping use LiDAR or camera feedback.
- **Scan first, measure again later.** The scan stores only what is in each zone. A cube's exact position is measured just before the grasp, so driving error does not carry over.

## Technical details

### Fine-tuning YOLOv8 for cube pose

A bounding box is not enough to grasp a cube: the gripper also needs its 3D position and rotation. The model therefore predicts the **four corners of the cube's top face** as keypoints, and one network does both detection and pose.

![Test images with predicted corners and the recovered 3D axes](docs/detections.jpg)

*Held-out test images. White dots are the predicted corners, and the axes are the pose recovered from them.*

| | |
| --- | --- |
| Base model | YOLOv8s-pose, pretrained on COCO human pose (17 keypoints) |
| New head | 5 classes, 4 keypoints. 355 of 397 weight tensors were transferred |
| Size | 11.4 M parameters, 29.4 GFLOPs at 640 px |
| Data | 736 photos: 568 train / 94 validation / 74 test |
| Labelled objects | 205 green, 183 blue and 181 red cubes, 179 holes, 60 buttons |
| Training | 50 epochs, batch 16, AdamW (learning rate 0.0011), mixed precision |
| Time | 8.5 minutes on a Tesla T4 |

Three choices mattered most:

- **No horizontal flips.** The corners are labelled in a fixed order. Mirroring an image reverses that order from clockwise to counter-clockwise, which would give PnP a wrong pose.
- **Box-only classes in a pose model.** The button and the hole need no pose, so their keypoints are set to "not labelled". They then add nothing to the keypoint loss, and a single model covers all five classes.
- **A separate class for the button.** It has the same colour as the red cube but far fewer photos (60). On the test set, neither was ever mistaken for the other.

### From four corners to a grasp

![PnP recovers the cube pose from four corners, and IK moves the arm above it](docs/pnp-ik.png)

1. **PnP:** the cube's top is a known 3 cm square, so `solvePnP` (IPPE-square) recovers its pose in the camera frame. Results are averaged over 3 frames.
2. **Forward kinematics:** the camera sits on the wrist. The current joint angles give the camera pose, which moves the cube into the arm's base frame.
3. **Inverse kinematics:** least squares finds joint angles that put the gripper 4 cm above the cube. A 5-DoF arm cannot reach every orientation, so IK solves for position only, and the last joint turns to match the cube. A solution is used only if its error is within 4 mm.
4. **Grasp and verify:** the gripper descends in 1 cm steps, closes and lifts. The gripper servo's position shows whether it holds something. A failed grasp is retried once.

An earlier version replayed a recorded arm motion, which missed whenever the cube had moved slightly. This is why the position is now measured every time.

### Recognizing zones with SIFT

Commands refer to zones by their picture ("the horse zone"). With only nine flat, known pictures, SIFT matching needs no training data and runs on the CPU.

![SIFT matches between the zebra reference and a robot camera frame](docs/sift-match.jpg)

*Matches that agree with one homography, between the reference picture (left) and the robot's camera (right).*

1. Match descriptors between each reference and the camera frame, keeping those that pass the ratio test (0.75).
2. Fit a homography with RANSAC and count the inliers (within 5 px).
3. **Divide by the number of keypoints in the reference**, then take the best score. The pictures range from 89 keypoints (apple) to 564 (cat), so raw counts favour detailed pictures.

### Planning with an LLM and a checker

Gemini 3.5 Flash-Lite receives the world state, the 7 actions, a few rules, four examples and the command. A response schema limits its output to a JSON list of valid actions, at temperature 0.

The format is then always valid, but the order can still be wrong. The checker replays the plan on a copy of the world state, tracking the gripper and every table. If a step is impossible, the exact error goes back to the model:

```text
plan      goto top_right → pick red → goto bottom_right → place → goto top_right → pick red
checker   step 6 (pick red): no red cube in zone top_right (it has none)
```

### Docking with LiDAR

Nav2 alone stops at a slightly different position and angle each time, which can leave the cube out of view or out of reach. The final approach uses the zone's own walls instead of the map:

1. **Square up:** fit lines to both side walls with RANSAC, and turn until parallel (within 5°).
2. **Approach:** drive until the table is 0.20 m away.
3. **Center:** slide sideways on the mecanum wheels to the middle of the two walls (within 1 cm).
4. **Final 0.12 m:** use odometry, because the LiDAR is unreliable this close.

## Results

### Detection and keypoints

Test split: 74 images, 84 objects.

| Class | Objects | Box mAP50 | Box mAP50-95 | Keypoint mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| Blue cube | 19 | 1.000 | 0.943 | 0.913 |
| Green cube | 19 | 1.000 | 0.949 | 0.843 |
| Red cube | 19 | 1.000 | 0.875 | 0.871 |
| Hole | 21 | 1.000 | 0.935 | box only |
| Red button | 6 | 1.000 | 0.950 | box only |
| **Mean** | | **1.000** | **0.930** | **0.876** (cubes) |

At the robot's confidence threshold of 0.5, all 84 objects are found with no false detections. On 52 of the 57 cubes, the mean corner error is below 10% of the cube's size in the image. Corner error ignores which corner comes first, because a cube looks the same after a quarter turn.

The main failure appears when a cube is seen from almost directly above. All four corner orders are then equally plausible, and the prediction can land between two of them.

### Planning

Gemini produced a valid plan on the first attempt for all 5 sample commands, covering swap, move and push, stack, and insert.

## Getting started

No robot is needed to try the vision model on sample frames from the robot's camera:

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python3 examples/detect_cubes.py     # prints each cube's 3D position, saves annotated images
```

Tests for the plan checker, wall fitting and SIFT: `cd project && python3 -m pytest tests`

<details>
<summary>Running on a JetRover</summary>

This needs the JetRover ROS 2 workspace with navigation, a saved map, the arm kinematics package and recorded arm poses, none of which are included here.

1. Copy `project/` into `~/ros2_ws/src/`, and `models/cube_pose.pt` to the path set as `yolo_model` in `project/config/mission.yaml`.
2. Add the nine wall pictures to `project/reference_images/`.
3. Set the zone positions and measured values in `mission.yaml`, then build and run:

```sh
cd ~/ros2_ws && colcon build --symlink-install --packages-select project
source install/setup.bash
export API_KEY=...                                               # Gemini

ros2 launch navigation navigation.launch.py map:=map_final       # terminal 1
ros2 run project llm "Place the cube in the horse zone into the bird zone."   # terminal 2
```

`ros2 run project try_action` runs single actions for testing. With `--voice`, the command comes from the speech-to-text app over rosbridge. If the robot has no internet, `tools/laptop_proxy.py` shares a laptop's connection over SSH.

</details>

## Code structure

| Path | Role |
| --- | --- |
| `project/project/llm.py` | Prompt, plan checker, the 7 actions and the main mission |
| `project/project/scan.py`, `world_state.py` | Zone tour and the world state |
| `project/project/pick.py`, `detector.py` | Cube pose from YOLO and PnP, grasp motion, object detection |
| `project/project/sift_label.py` | Zone recognition |
| `project/project/align.py` | LiDAR docking |
| `training/train_cube_pose.ipynb` | Fine-tuning notebook with the outputs of the final run |
| `training/capture_images.py` | Collects training photos from the robot's camera |
| `models/cube_pose.pt` | Fine-tuned weights |
| `examples/detect_cubes.py` | Vision demo without a robot |

The training photos are not included.

## Limitations

- The training, validation and test photos were taken in the same sessions, so the test scores are likely optimistic for other rooms, lighting or cubes.
- Placing, inserting and pressing the button use fixed arm motions without camera feedback, and depend on accurate docking.
- Zone positions are set by hand for one map, and the plan is not revised if a step fails.

## Credits

Built as the final project for *Electronics Design Lab: AI for Robot Intelligence* (EE.40005) at KAIST, Autumn 2026.

- **Provided by the course:** the SLAM code used to build the map, and the Whisper speech-to-text app. Neither is included in this repository.
- **Libraries and models:** [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0), [OpenCV](https://opencv.org), [Nav2](https://nav2.org), [Gemini API](https://ai.google.dev), [Whisper](https://github.com/openai/whisper)
- **Papers:** SIFT (Lowe, 2004) and IPPE (Collins and Bartoli, 2014)
