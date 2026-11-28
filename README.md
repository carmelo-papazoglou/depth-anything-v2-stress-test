# Depth Anything V2 Stress Test

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/carmelo-papazoglou/depth-anything-v2-stress-test/blob/main/depth_anything_v2_stress_test.ipynb)

Can a single camera tell a drone what's in front of it? Before my QMIND team relied on
[Depth Anything V2](https://huggingface.co/depth-anything) for obstacle avoidance on our quadcopter, I wanted to find
where it breaks. I compared the **Small, Base and Large** models on photos chosen to make them fail (thin structures, glass and mirrors), then ran the model
over handheld video with drone-like motion.

In every depth map, **brighter means closer**.

## Findings

### 1. The Small model breaks up a railing where the metal reflects light
All three models detect the railing, but Small loses part of one bar where it has a slight reflection, treating that
section as open space. Base and Large keep the bar whole. A drone using the Small model could see a gap that isn't there.

![Railing: Small, Base and Large compared](images/rails_comparison.png)

Close-up of the same area:

![Close-up of the railing in the Small and Large models](images/rails_small_dropout.png)

### 2. Thin plant stems separate the model sizes
Small blurs the thinnest stems into the surrounding grass. Base and especially Large keep many individual stems as
separate close objects.

![Bush with thin stems: Small, Base and Large compared](images/bush_comparison.png)

### 3. Glass is invisible to all three models
This is the clearest failure. Every model looks straight through the window and places the chairs behind it at their
real distance, so the glass wall barely registers (Large picks up the window frames most). A drone relying on these
depth maps would treat a glass wall as open space.

![Glass windows: Small, Base and Large compared](images/windows_comparison.png)

### 4. Mirrors look like open space too
The same failure as glass, from a different cause. Instead of treating the mirror as a flat surface on the wall, all three
models look *into* the reflection and place the reflected room far behind the wall. Base and Large even estimate depth
for the reflected chair and desk, while Small blurs the inside into a smooth gradient. A drone relying on these depth
maps would treat a mirror as an opening it could fly into.

![Mirror: Small, Base and Large compared](images/mirror_comparison.png)

### Why this matters
These are exactly the obstacles a camera-only drone is most likely to hit: wires, railings, branches, glass and mirrors.
They also matter because my team is distilling a small version of this model to run onboard an NVIDIA Jetson Nano, and
the results show smaller models losing detail that the larger ones keep.

## Video tests

I split handheld clips into frames at 10 fps with FFmpeg, ran every frame through the Large model, and stitched the
depth maps back into side-by-side videos to see how depth estimates hold up under motion.

**Sharp, drone-like turns around a kitchen**

![Side-by-side depth video with sharp turns](media/kitchen_turns.gif)

Through fast turns and dim, purple-lit rooms, the depth maps stay coherent: cabinets, counters and small objects like
the toaster and paper towel roll keep sensible depths from frame to frame.

**Walking toward an object, with a shadow in the scene**

![Side-by-side depth video approaching a planter](media/approach_shadow.gif)

The planter and its thin grass get sharper and brighter as I walk closer, as they should. My shadow on the ground is
correctly ignored and never appears as an obstacle, which matters for a drone flying outdoors in sunlight.

## How it works

1. Load Depth Anything V2 through the Hugging Face `transformers` depth-estimation pipeline.
2. Run each test photo through all three model sizes and plot the depth maps next to the original with Matplotlib.
3. For video, extract frames with FFmpeg, run each frame through the model, and stitch the depth frames back together.

## Running it

Open the notebook in Colab with the badge above and use a GPU runtime (Runtime → Change runtime type → GPU).
Upload your own photos and clips with the file names the notebook expects (`car.jpg`, `rails.jpg`, `bush.jpg`,
`windows.jpg`, `mirror.jpg`, `clip.MOV`, `clip2.MOV`), or edit the names in the cells.

**Built with:** Python, Hugging Face Transformers, PyTorch (via the pipeline), Matplotlib, Pillow, FFmpeg, Google Colab
