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

## Privacy principles (top priority)
Mirra lives in people's homes, so privacy and security come first (Pranav, 2026-12-18).
- **Images and body data never leave the device.** All AI runs on the mirror. Models are downloaded once, then load offline with telemetry off.
- **Store as little as possible.** Keep fingerprints (lists of numbers) and text, not photos. Small garment thumbnails only if the user turns them on.
- **Encrypted at rest** (AES-256), keys held in a hardware secure element / TPM on the mirror.
- **Hardware camera shutter** plus a camera-on LED wired to camera power, so it can't be faked by software.
- **Cloud features are opt-in** and send only derived, non-image data, end-to-end encrypted.
- **Quantum-safe by default:** standard post-quantum key exchange (NIST ML-KEM, hybrid with X25519) for mirror-phone links and sync, AES-256 at rest, signed software updates (ML-DSA or hybrid). Never invent our own crypto.
- **Prototype exception:** while prototyping, Pranav's own test photos may run in a cloud notebook (Colab). No other user data goes to the cloud.

## Wardrobe recognition (step 1) details
- **Two ways to add items:** (a) the mirror camera sees you wearing it (photos or video), (b) phone photos of the item, via a mobile app later (a Colab notebook for now).
- **What it recognises per item:** type (t-shirt, jacket, jeans...), colour, and style details: fit (slim, regular, oversized), sleeve, neckline, pattern, likely fabric. These are guesses the user can correct.
- **Size:** the camera can't read it, so the user types it when adding (S/M/L, numeric, US/UK/EU/IN). We store what they typed plus a region-neutral value (letter size for tops, waist inches for pants, EU size for shoes).
- **Next:** snap the brand/care label and read size, brand and fabric from it automatically (on-device text reading), with typing as the fallback.
- **Models (all open, run locally):** person finder DETR (`facebook/detr-resnet-50`, Apache-2.0), clothes segmenter SegFormer (`mattmdjaga/segformer_b2_clothes`, MIT, but trained on the research-only ATR dataset: must retrain on commercially licensed data or swap before selling), fingerprints CLIP (`openai/clip-vit-base-patch32`, MIT).
- **Known limits:** a jacket worn over a t-shirt counts as one "top" (the segmenter has one upper-body class). First test (40 public fashion photos, 2026-12-21): runs about 2 s per photo on a plain cloud CPU. With general-purpose CLIP fingerprints, a 0.92 threshold catches ~87% of repeat sightings and wrongly matches ~2% of look-alike items (plain black shoes, black leggings); a "maybe, please confirm" band (0.86-0.92) covers the gap. Style guesses are rough (about 50% confident on average). Next upgrade: a fashion-trained fingerprint model (e.g. Marqo-FashionSigLIP, Apache-2.0) and tuning on Pranav's own clothes.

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
