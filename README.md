# FormCheck pose viewer

FormCheck analyzes workouts from an MP4 or webcam using MediaPipe pose
landmarks. The command-line viewer analyzes bicep curls, and the Streamlit app
supports standing bicep curls, bodyweight air squats and standard floor push-ups.

## Install

MediaPipe currently works most reliably with a supported 64-bit CPython release
(Python 3.10-3.12 is a safe choice). Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project pins MediaPipe `0.10.21` because newer releases removed the legacy
Pose Solutions API used by this initial viewer. If another MediaPipe version is
already installed, replace it with the pinned version:

```powershell
python -m pip install --force-reinstall -r requirements.txt
```

On macOS/Linux, activate it with `source .venv/bin/activate` instead.

## Run

Use the default webcam:

```powershell
python pose_viewer.py
```

Use another webcam (for example, camera 1):

```powershell
python pose_viewer.py 1
```

Use a video file:

```powershell
python pose_viewer.py "path/to/workout.mp4"
```

Webcam output is mirrored by default. Add `--no-mirror` to disable that. Press
`Q` or Escape while the video window is focused to exit.

## Streamlit web app

Install the dependencies, then start the interactive upload dashboard:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Streamlit opens the app in your browser. Choose an exercise, upload an MP4,
and select **Analyze video**. The result includes the pose skeleton, joint angle,
completed and partial reps, and form cues. You can play or download the analyzed
video afterward.

Choose **Live camera** under **Input source** to analyze your webcam in real
time. Select **START** in the camera panel and allow camera access when the
browser asks. The live session resets its rep count whenever the camera stream
is restarted.

## How rep and form checks work

Choose the exercise and the side closest to the camera. Use a steady side view.
A rep starts at the prescribed start position, reaches the range target, and
returns to the start. A return after a shorter excursion is a partial attempt.
A completed rep passes the form check if its form cue did not persist for three
consecutive frames. If a required landmark is out of frame or its visibility
drops below 0.60, the app discards the in-progress attempt and waits for the
start position again.

| Exercise | Full-range check | Form cue |
| --- | --- | --- |
| Standing bicep curl | Start and finish at 160° elbow angle or greater, with a curl to 30° or less in between. The app lets you adjust both limits. | Keep the upper arm still if the angle between the torso and upper arm changes more than 20° from the start. |
| Bodyweight air squat | Start and finish with a hip angle of at least 155° and a knee angle of at least 160°. At the bottom, the tracked hip must appear level with or below the knee, with a knee angle of 100° or less. | Keep the heel down if its height relative to the forefoot rises by more than 18% of the projected foot length. |
| Standard floor push-up | Start and finish at an elbow angle of at least 160°, with an elbow angle of 90° or less at the bottom. | Keep the shoulders, hips and ankles aligned if the projected angle at the hip falls below 160°. |

The values above are initial software thresholds. Camera angle, placement and
landmark quality affect the measurements. A passed rep means it met the range
target and the form check listed above. Validate the thresholds against labeled
clips before treating them as reliable coaching feedback.

### Technique and measurement sources

- [Mayo Clinic dumbbell curl demonstration](https://www.mayoclinic.org/healthy-lifestyle/fitness/multimedia/biceps-curl/vid-20084675)
- [CrossFit air squat technique and range standard](https://www.crossfit.com/essentials/the-air-squat)
- [ACE push-up technique](https://www.acefitness.org/resources/everyone/exercise-library/41/push-up/) and [ACE assessment guidance on 90° push-ups](https://www.acefitness.org/groupfitnessresources/pdfs/GFI_Assessments.pdf#page=4)
- [Study of how camera orientation affects BlazePose elbow estimates](https://pubmed.ncbi.nlm.nih.gov/40644081/)
