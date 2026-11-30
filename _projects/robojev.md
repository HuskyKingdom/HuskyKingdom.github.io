---
layout: page
title: RoboJev
description: Testing the new generation of decision models (Jev, Laya, PlayJev and the OpenAI Decisions API) as the brain of a robot arm for the atomic action of grasping.
img: assets/img/robojev/cover.jpg
importance: -1
category: Industrial
toc:
  sidebar: left
---

<div class="row justify-content-center">
    <div class="col-sm-5 mt-3 mt-md-0">
        {% include video.html path="assets/video/robojev/robotjev_demo.mp4" class="img-fluid rounded z-depth-1" controls=true muted=true %}
    </div>
</div>
<div class="caption">
    RobotJev on a Rokae AR5 arm: open-vocabulary grasping from a language instruction or a click, with grasp force adapted to the object.
</div>

## Overview

Since September 2026 a new kind of model has appeared: the **decision model**. It does not generate text. The caller gives it the current state and a question with fixed options, and one forward pass returns a probability for every option. Questions come in three forms: multiple choice, yes/no predicates and scores.

This makes decision models a natural fit for closed-loop robot control, where a decision is needed at every step. A generative model call took 4–5 s in our tests, while a decision model answers in one pass, in tens of milliseconds when run locally. Its output is already a distribution over actions: the options are moves such as up, down, left, right and close the gripper, the model picks one, and code executes it with step sizes and safety checks kept in rules.

RoboJev tests whether these models can drive a 7-DoF Rokae AR5 arm through the atomic action of **grasping**, in two projects:

- **[RobotJev](https://github.com/Vector-xxr/RobotJev)** (September 23–30, 2026) uses the open models Laya and PlayJev with a two-finger gripper.
- **[RobotDecision](https://github.com/Vector-xxr/RobotDecision)** (October 12–15, 2026) uses the OpenAI Decisions API with an Inspire dexterous hand.

A later build, **v1.5**, turns the grasp into a platform atomic action on a Tianji Marvin arm. It keeps the same gripper and top camera, and replaces model servoing with tracking and analytic planning; an optional mode lets a person choose the grasp pose in the browser.

## RobotJev

### From Jev to Laya to PlayJev

**Jev**, released by TypeSafe AI on September 15, 2026, is only available as a hosted API, with no weights to run locally or fine-tune. Its open alternative **Laya** (Convai Innovations, Apache 2.0) is a 421M-parameter ModernBERT-large encoder with a decision head. It is non-autoregressive: the input goes through the encoder once and the option probabilities are read from the head.

Laya only reads text, so the scene first went through YOLO detection and the offset was written as a sentence, such as "the apple is 18 centimetres to the left of the gripper". Phrasing decided everything. Written as `dx=+0.180 m`, the model got 1 of 8 directions right; rewritten in plain words and with the magnitude removed from the question, it reached **87.5%** on six-way direction choice (chance is 16.7%). It could not read magnitudes at all: as the distance went from 30 cm down to 1 cm, its probability of choosing a large step stayed between 0.11 and 0.23, and its probability of closing the gripper did not change with distance.

**PlayJev** (OmniJev) can see. It is a Jev-style multimodal model built on Qwen3.5-0.8B and trained on frames from small games: given a frame and action options, one forward pass returns a probability for each action. Fed real camera images, it failed. Mirroring the image did not swap its answers, and painting out the target made "left" more likely.

### Turning the robot into Snake

The fix was to show PlayJev a world it already knows. The offset between gripper and target is measured by the cameras and calibration, then drawn as a **Snake board**: a dark blue grid with a white block for the gripper and a red block for the target, asked with the exact wording of the Snake game. On this board PlayJev chose the right direction in **120 of 120** random states, mirrored boards included, and made 250 correct decisions in a simulated closed loop of 8 targets.

Two details mattered:

- Only axes with at least 30% of the largest offset are drawn. With both axes drawn, the model often corrected the smaller one first.
- Oscillation in the loop came from step sizes, not from the model, which chose correctly at every step. The per-axis dead zone was set to half a fine step, and the coarse or fine step is chosen from the error on the selected axis rather than the total distance.

### Grasping pipeline (v1.0)

PlayJev only aligns the last few centimetres. Everything else is measured: where the object is, how tall and wide it is, and how hard to squeeze.

1. **Top-down localization.** A Gemini 335 depth camera above the table runs YOLO-World on a few phrasings of the object from the instruction, with a CLIP check against background descriptions. MobileSAM segments the object, and depth gives its point cloud, support plane, height, width and grasp point. Tall objects are grasped at the top section, so a bottle is grasped by its cap. In click mode, the user clicks the object instead.
2. **Graspability.** There is no workspace box. An object is graspable only if the width above the grasp height fits the 98 mm gripper with margin, and inverse kinematics has a solution at the grasp, pre-grasp and transit points.
3. **Approach.** The arm moves to a pre-grasp point 10 cm back along the wrist camera's line of sight, then descends vertically.
4. **Wrist hand-off.** The arm jogs ±1 cm along each axis, and optical flow with depth gives the mapping from arm motion to wrist-image motion. If the wrist and top cameras disagree on the object's height, as with transparent objects, the arm falls back to a straight approach from the top-camera estimate.
5. **Force and grasp region.** CLIP classifies the object as fragile, soft or hard, which sets grip force and closing speed, and picks the upper, middle or lower part to grasp.
6. **PlayJev servoing.** At each step the offset between the grasp point and the gripper centre is drawn as a Snake board and PlayJev picks a direction, which is mapped to arm motion. Steps are 12 mm when far and 5 mm when close, and alignment is reached below 6 mm.
7. **Grasp and verify.** The gripper closes at the chosen force and lifts 60 mm. Success requires both the gripper reading to match the object width and the object to move with the wrist camera.

The arm stops if it receives no command for 0.25 s, so a watchdog thread resends targets while perception runs YOLO-World, CLIP and SAM.

### Results

| Test | Result |
| --- | --- |
| Laya, direction (6-way) | 87.5% (21/24), chance 16.7% |
| Laya, step size (large or small) | 0%, chance 50% |
| PlayJev on real camera images (zero-shot) | Unusable |
| PlayJev on Snake boards | 120/120 directions, unchanged under mirroring |
| Real-robot grasping | Ping-pong ball (2 mm alignment error), blue socket (3.7 mm), yellow tape (4.7 mm), egg (fragile setting), water bottle (by the cap), ball in a tray (straight approach). Failed on a white charger. |

### Implementation (v1.5, current build)

The version now deployed on the robot platform is a rewrite. It exposes two atomic actions, **grasp** and **grasp_select**, which a bridge process on the workstation executes when the platform sends a plan. Finding, tracking, planning, approach, closing and recovery are shared; the actions differ only in where the grasp pose comes from. This build does not call a decision model: alignment, force and success are measured, and the pose is planned.

| | Grasp | Optional grasp |
| --- | --- | --- |
| Grasp pose | analytic planning from the object's width and height | GraspGenX candidates plus analytic ones, **chosen by a person in the browser** |
| Human input | none, unless no object is found | pick 1–5 in a pop-up; number 1 is used after 60 s |
| Parameters | target (text or reference image), grasp depth, speed | target, speed |
| Shared | finding, tracking, streaming, safety gate, close test, lift, put-back | same |

#### Platform

- **Arm.** Right arm B of a Tianji Marvin, the only arm moved.
- **End effector.** Flange, a six-axis force sensor (Ø80 × 28 mm, about 50 mm with the adapter), then the TG9801 gripper. The tool centre point is the grip centre, 135 mm along flange +Z and unrotated; tool X is the opening direction and tool Z the approach direction. The fingertips are 75 mm beyond the TCP, and the last 45 mm of the fingers are the pads. Load 1.33 kg.
- **Gripper.** Modbus at 115200. The reading is 0 fully open and 1 closed; an empty close reads 0.99–1.05, and holding an object normally reads 0.3–0.9.
- **Camera.** One Gemini 335 above the table, depth aligned to colour, with a stored extrinsic. The world frame is the right arm base, +X right, +Y forward, +Z up, in metres. The observation pose is [90, −90, 0, 0, 0, 0, 0]°, TCP at (174, 0, 831) mm, chosen so the arm does not block the camera.

#### Before moving

A disabled bridge or a missing extrinsic stops the run before the first step and states the reason. The camera opens without a reset, and USB is reset only if the frame rate is wrong. The arm and gripper connect, and the controller's tool for arm B is checked: all zeros, which means the controller restarted, are restored from the controller file; any other value stops the run. The gripper reading is then checked. Between 0.05 and 0.95 means something is held while the bridge does not remember holding it, so the run stops and asks for recovery instead of dropping the object when the gripper opens. At start-up the bridge also disables itself if the arm is not at the observation pose or the gripper looks occupied.

#### Camera check

Each run compares a fresh frame with the calibration reference. ORB features vote for the largest consistent motion; more than 4 px of translation or 0.5° of rotation is suspicious. A suspicion is rechecked on the top 23% band of the image, where the far shelf and table edge are never moved, using both features and phase correlation; the camera counts as moved only if both agree. A table tilt above 1.5° according to the extrinsic also counts. If the camera moved, the run stops and asks for recalibration. This covers the camera only: a shifted robot base is invisible to it, and a 12 cm base shift produced an empty grasp in testing.

The table plane is re-estimated from each frame and used for collision checks; a large change is adopted only once the support under the target agrees with it.

#### Finding the object

- **Text.** Chinese is translated through a fixed glossary, and a word outside it is an error. Depth bumps give candidates, YOLO-World boxes them, MobileSAM segments them, and CLIP ranks them by the text; the best graspable one of the top three is used.
- **Reference image.** YOLO finds the object in the reference and in the camera frame, depth adds candidates, and CLIP with the background removed plus colour score them. The best must lead the second by at least 0.15.
- **Neither.** The browser waits 120 s for a click, and the clicked point is segmented.

An object is graspable only if the planner below finds a solution for it.

#### Tracking

MobileSAM re-segments each frame from the previous mask, and an α–β filter gives position and velocity. Pixels measured at table height are dropped as shadow, while pixels without depth are kept. The centre is taken from the full mask horizontally, with depth-less pixels projected onto the top surface, and from measured depth vertically; using only valid depth made the centre jump 1–3 cm between frames and look like motion. A predicted region covered at least 8% by the arm's projection is occluded, and the position freezes at the last sighting; unoccluded with no measurement for 0.5 s is lost. Planning reads the tracker's recent frames instead of taking another picture.

#### Planning

The support plane is the horizontal surface directly under the object, including a plate or board. Height is the 97th percentile above that plane. Objects under 70 mm are grasped at half height; taller ones are measured layer by layer down from the top until the width changes, so a bottle is grasped by the cap. The grasp point and widths use the points above the grasp height, including the filled depth holes.

The gripper cannot point straight down, because the table is at shoulder height and J6 bends only ±60°. Tilts of 75°, 45° and 60° from vertical are tried in that order, and the opening direction stays horizontal across 12 headings from 0° to 165° in 15° steps; widths above 98 − 12 mm are skipped. Each candidate is checked end to end:

- the TCP retreats along the approach so the grasp point sits at the requested depth inside the pads; without a depth the deepest feasible one is used, stopping where the palm would touch the object;
- the lowest point of the gripper, modelled as the open fingers plus body and force-sensor section, stays at least 5 mm above the support, lifting the grasp point up the object if needed;
- inverse kinematics succeeds (the SDK solver, then a scan of arm angles), with joint-limit margins, clearance for elbow, wrist and flange from the table, and no reach across the body;
- the scene point cloud does not intersect the gripper at the grasp, approach and descent poses;
- a pre-grasp 10 cm back along the approach (8 or 6 cm if that is unreachable) has a valid straight-line move to the grasp, and the joint path from 200 mm above to the observation pose is clear.

If nothing passes, the action reports that it cannot grasp, with a count per reason. If the requested depth is impossible, it uses the closest depth it can and says so rather than failing.

#### Execution

The gripper pre-opens to the widest object direction plus 12 mm. The arm goes from the observation pose to the point 200 mm above by joint interpolation, through an intermediate pose if needed. From there to the pre-grasp it moves at 40 mm/s, and from pre-grasp to grasp at 15 mm/s, both scaled by the platform's speed setting. Joint targets are streamed at 100 Hz, and the endpoint follows the tracker, correcting laterally at up to 40 mm/s. If the target moves, the arm stops and waits. Before the last 30 mm the target must be settled below 10 mm/s (20 mm/s while occluded) with a small lateral error, and no lateral correction is applied inside 30 mm.

If the target moves several centimetres or is lost, the approach is abandoned: the arm retreats, lifts vertically and replans in place, at most twice. After a loss it takes a new frame and finds the object again.

A safety gate runs during streaming. Stale controller frames, an arm error, a mismatched command echo, a following error above 3°, excessive smoothing lag, or a change in the controller's external force estimate beyond 10 N·m on J1–J2, 6 on J3–J4 and 3 on J5–J7 triggers a soft stop and disables the bridge.

#### Closing and recovery

The gripper closes at force 50 and speed 1000. A reading of 0.95 or more means it closed empty: the object is put down, the gripper opens, the arm lifts, and the object is relocated and grasped again, up to three times without returning to the observation pose. On success the arm lifts 60 mm vertically and the camera checks that the object came with it.

The bridge remembers what it holds and where it grasped, in memory only; this is why the gripper is checked at start-up and before every run.

#### After the grasp

- **End** puts a held object back along one of several fully checked routes (level to above the drop point and down, lower first and then across, or a joint-space change of arm angle), opens, retracts and returns to the observation pose.
- **Release** lowers to the grasp height where the arm is, opens and lifts 60 mm. If the point is out of reach it still releases within 10 mm and refuses above that.
- **Move** translates the TCP and truncates the path to what is reachable, reporting the shortfall.
- **Recover** is the browser button for a stopped or disabled bridge. It shows a camera frame, asks whether to release or keep a closed gripper and retreat, then backs off along the approach, lifts and returns home, checking every segment, and re-enables the bridge.

#### Optional grasp

Optional grasp adds one stage between finding and tracking: choosing the pose.

The object's masked points are prepared for GraspGenX. Because the camera mostly sees the top face, the edge ring is extruded vertically down to the support plane on a 3 mm grid, otherwise the generator only proposes grasps on the top edge. A local GraspGenX service generates candidates with a gripper description that must match the tool (flange face, Ø80 × 50.5 mm force-sensor section, TCP 135 mm ahead); a mismatch is refused. Each generated pose is converted to the TCP frame and both 180° finger symmetries are tried. About 1000 poses are generated per round and verified in score order until 40 pass.

Each candidate is screened: the opening axis is within 15° of horizontal, the pads contain at least min(15 mm, half the object height), inverse kinematics and the table, neighbour and approach checks pass, and the 60 mm lift is pre-checked. If the palm is too close to the table, the pose retreats along the approach.

Analytic candidates are added with the same planner as plain grasp, at tilts from 82.5° down to 15° in 7.5° steps, at the object centre and at ±30% along a long object, across the opening directions, with the same grip and lift checks. GraspGenX's discriminator scores them. Up to five are kept that differ by at least 40° in pose, relaxed to 25°, 15° and 10° if needed, or by at least 3 cm in grip centre.

The browser then shows a top view with both fingers, contact points, approach arrows and a number for every candidate, plus a side-view card per candidate, three per row, scrolling. Each candidate gets a sentence: which side it comes from, how far it tilts, how the fingers close, the gripped width, how far below the top it grips, and which end of the object. The bridge asks the question with the image; the pop-up offers 1 to N or "do not grasp". With no answer in 60 s, candidate 1 is used. Choosing "do not grasp" returns home and fails the step.

After the choice, every replan is constrained to it. If the object centre is still within 2 cm, the chosen pose is reused after a feasibility check, without re-scoring, so it cannot be replaced. If the object moved further, or the chosen pose no longer works, candidates are regenerated (at least 12) and the one closest in direction and position is taken, with the difference logged. Approach, closing, retries and put-back are the same as plain grasp.

#### Logs and tests

Every run writes a directory with the full log, the platform plan, the first frame and mask, the tracker and stream records (the stream at 10 ms), control steps, lost-target frames and, for optional grasp, the candidate image and poses. Offline suites cover planning, the safety gate, put-back routes, grasp depth, table estimation, depth-hole filling, gripper checks and the camera check, plus the bridge, tracking, optional grasp and reference matching.

## RobotDecision

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include video.html path="assets/video/robojev/robotdecision_run.mp4" class="img-fluid rounded z-depth-1" controls=true muted=true %}
    </div>
</div>
<div class="caption">
    A RobotDecision run: top-down view with lettered arrows, wrist view with the green target ring, and side view. Each step shows the chosen action and the stage it belongs to.
</div>

RobotJev needs a heavy vision pipeline so that the model only chooses a direction. RobotDecision removes it: the **OpenAI Decisions API** looks directly at three camera views (top-down, wrist and side) and picks one preset action per step, driving the AR5 with an Inspire RH56E2 hand to grasp a socket on a whiteboard. The hand uses only thumb and index finger as a two-finger gripper.

### What the API is like

- It only chooses among given options and never outputs coordinates or distances, so step sizes and safety checks stay in rules.
- Latency is about 0.4 s for text and 0.7 s with a wrist image.
- Repeated identical requests return identical answers, so uncertainty cannot be estimated by resampling.
- Multiple-choice answers depend on option order and are overconfident. Every choice is therefore asked twice, in forward and reversed order, and executed only if both agree. Yes/no probabilities are more reliable and are used for gating.
- A fixed scene description must be part of the input. Without one, it did not recognize robot fingers filling a quarter of the frame; with a sentence on where the camera is mounted and what the fingers look like, it identified them every time.

### Finding the right questions

The questions were designed offline on recorded images before moving the arm: 200 sets of three views from a replayed VR demonstration, labelled by forward kinematics, plus 50 sets on a grid above the socket.

| Version | Question | Accuracy |
| --- | --- | --- |
| v1 | Two images, choose 1 of 10 actions | 21%, essentially guessing |
| v2 | Lettered direction arrows drawn on the top view, letters shuffled every frame | 83% horizontal, 83% mirrored |
| v3 | Arrows, plus a green ring on the wrist view and two yes/no questions | 85% overall; 94% beyond 150 mm, 12% within 60 mm |
| v4 | Adding the side view | 53% |
| v5 | One combined "next step" question with arrows on the wrist view | 35%, closes too early |
| Split | Wrist view only: "which arrow points from the ring to the socket"; a dashed inner ring for closing | 77% direction; 8/10 correct closes, 0/72 false closes |

Up close, the top view is blocked by the hand, and the model cannot convert a wrist-view offset into a top-view arrow, because the wrist camera is rotated 45° and mirrored relative to the top view. The final design therefore asks by distance: the top view when far, a dedicated wrist question when near, and the double ring to decide when to close.

### Final controller

Each step first asks where the socket is relative to the wrist ring, which selects the stage:

| Stage | Images given | Options | Step |
| --- | --- | --- | --- |
| Coarse (socket not in wrist view) | Top view with four lettered arrows | Arrow | 20 mm |
| Approach (outside the ring) | Top and wrist views with matching arrows | Arrow | 15 mm |
| Inside the ring | Wrist view (ring, centre, arrows) and side view | Arrow, descend or close | 5 mm move, 8 mm descent |

Grasp success is read from the fingers: if both fingers are blocked before reaching their commanded position, the socket is held; on an empty grasp the hand opens, lowers 5 mm and tries again, up to 4 times. Safety uses only physical criteria: reachable IK with under 1 mm error, joint-limit margins, at most 10° per joint per step and a minimum flange height.

### Results

All **6 real-robot runs held the socket on the first close**, taking 57–107 steps and 176–262 s including placing it back and returning home. The acceptance run took 102 steps and 185 API calls in 262 s, with 35 steps re-asked because the forward and reversed answers disagreed.

Two limits showed up:

- **Speed.** A call takes 0.4–0.7 s (median 0.57 s). That is faster than a 4–5 s generative call but about 25 times slower than local PlayJev at 23 ms, and every choice is asked twice.
- **Rotation.** Asked how to rotate the wrist, the model was right 13 of 28 times across both orders (46%), no better than chance, so the grasp orientation is copied from a VR demonstration.

## Conclusions

Decision models bring two real advantages to vision-language-action tasks:

- **Broad multimodal knowledge without training.** They understand spatial language (Laya, 87.5% on direction), tell whether a target is in view (OpenAI, 91–100%) and read arrows drawn on an image (83%, unchanged under mirroring).
- **Low latency.** One forward pass gives action probabilities: 23 ms for local PlayJev and 0.4–0.7 s for the OpenAI Decisions API, against 4–5 s for a generative call.

Embodied use still needs **domain adaptation**. Zero-shot, the models cannot read magnitudes, cannot see geometry in real images and cannot handle viewpoint rotation. In both projects the adaptation lives entirely in the input, by drawing the state as a game board, adding arrows and rings to images and splitting questions, while the models themselves are not trained.

## Hardware

| Component | RobotJev (v1.0) | RobotDecision |
| --- | --- | --- |
| Arm | Rokae AR5 (7-DoF) | Rokae AR5 (7-DoF) |
| End effector | Hangkai HKVR-TG9801 two-finger gripper (98 mm) | Inspire RH56E2 dexterous hand |
| Top camera | Orbbec Gemini 335 | Orbbec Gemini 335 |
| Wrist camera | Orbbec Gemini 305 | Orbbec Gemini 305 |
| Side camera | — | UGREEN 1080p |
| Compute | RTX 5070 Ti 16 GB (PlayJev uses about 3.6 GB) | OpenAI Decisions API |

## Resources

- [RobotJev source code](https://github.com/Vector-xxr/RobotJev)
- [RobotDecision source code](https://github.com/Vector-xxr/RobotDecision)
- [PlayJev model card](https://huggingface.co/omnijev/playjev-0.8b)
- [Jev, Laya and the emerging role of decision models](https://runware.ai/blog/jev-laya-and-the-emerging-role-of-decision-models)
- [OpenAI Decisions API public beta](https://letsdatascience.com/news/openai-opens-decisions-api-public-beta-b69a1e40)
