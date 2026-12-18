# Mirra — Product Plan (v0.1, 2026-12-18)

*Codename. Owner: Pranav. Living doc: update as decisions change.*

## Vision
A mirror that fits every part of life (bedroom, bathroom, gym). A customizable home screen plus an app gallery of mirror apps (Wardrobe, Hairstyle, Fitness, more later). Built **modular**: hardware, core software, and apps each keep value on their own.

## The edge
**A mirror that knows your body and your closet without you doing anything.**
1. **Zero-effort wardrobe:** walk past in a new jacket and it registers. Auto outfit diary.
2. **True fit:** repeated body measurements plus brand size charts and fabric give you "get the L, the M is tight in the shoulders".
3. **Purchases auto-added:** order-email parsing now, retailer checkout integration later. Retailer pitch: fewer returns.
4. **Realistic try-on:** rendered images first, real-time digital-mirror try-on as the long-term moat.
5. **Private by design:** camera processing on the device.

## Key decisions
- No custom OS. Linux/Android underneath, our UI and apps on top.
- Try-on runs in **digital mirror mode** (camera feed plus screen). An overlay on a two-way mirror can't line up with the reflection.
- LiDAR optional. Camera-based body estimation first.
- Don't build AI from scratch. Start from open pretrained models and train our own only for clothes-on-body.
- Real-time approach: a parametric body model (shape "sliders") plus garment templates from size charts, pre-simulated across many bodies, sizes and poses (Blender/CLO-style cloth sim), so a trained model renders live and textures it with the product's look.
- Compute: rent cloud GPUs for training. Prototype on cloud and laptop. Pick the device chip later (Pi-class for basic apps, Jetson-class for on-device try-on).

## Build order
1. **Wardrobe recognition:** from camera/video, detect clothing items, fingerprint them, match to saved items, prompt to add new ones. (Phone videos as input.)
2. **Body measurement** from camera/video.
3. **T-shirt pipeline:** one t-shirt template simulated across many body shapes and sizes. First piece of the pre-made library.
4. Still-image try-on, then real-time try-on.
5. Mirror hardware prototype, home screen, app gallery.

## How we work
- Pranav: product owner. Decides, tests, reviews pull request summaries. No coding required.
- Strategy thread: brainstorming and decisions. Engineering threads: one per task, work through PRs in this repo.
- This plan plus project memory = shared source of truth.

## Open questions
- First target user (self/friends vs. a specific group)?
- Budget envelope for cloud GPUs and parts.
- Final product name (Mirra is a codename; needs a trademark check).
