# Six-camera overlap check (Super 6 cap)

Place recognition between the six cameras of a Super 6 take, scored against the overlap
that the calibration says the cameras have.

| file | what it is |
|---|---|
| `download.sh` | fetches the sessions into `/workspace/prateeth/six-cam-data/` |
| `sixcam.py` | session reader: time alignment, frame decoding, motion, calibration, overlap; also a command line |
| `vpr_methods.py` | BoW, VLAD, NetVLAD, Patch-NetVLAD, EigenPlaces, SALAD, BoQ, MegaLoc |
| `overlap_check.py` | overlap between the six frames of chosen moments: each method's similarity next to the calibrated overlap |
| `vpr_benchmark.py` | runs the methods and writes `results.md`, `results.json`, `benchmark.png` |

## On the pod

```sh
sh download.sh                 # both sessions, 12.2 GB; `sh download.sh 2` for one
pip install -r requirements.txt

D=/workspace/prateeth/six-cam-data
python sixcam.py sync    $D/session1           # alignment check; should print median 0.320 ms
python sixcam.py overlap $D/session1           # 6x6 overlap from calibration.json
python sixcam.py moment  $D/session1 --at 585 --out moment.png

python overlap_check.py $D/session1                 # 20 moments, six frames each; a few minutes
python overlap_check.py $D/session1 --at 585        # one moment

# only if you want the full retrieval benchmark:
python vpr_benchmark.py $D/session1 --smoke    # 12 moments: does every method load and run?
python vpr_benchmark.py $D/session1 --out vpr_out_s1
python vpr_benchmark.py $D/session2 --out vpr_out_s2
```

The full run samples a moment every 2 s (about 580 moments, 3480 frames for session 1).
Frames are decoded once into `<out>/frames_*`, descriptors are cached per method, so a
second run only redoes what is missing. `--methods netvlad,megaloc` runs a subset.
Model weights download on first use (torch.hub, Hugging Face, and `weights/` for NetVLAD).

## How the cameras are lined up

Pulse number `g = round(host_ns * 30 / 1e9)`; frames with the same `g` are the same moment.
Row numbers are never used for pairing: each camera starts on its own first picture.
Frames are decoded forward from the start of their 30-second piece. Jumping to a frame
number with OpenCV lands one picture off in pieces where a camera skipped a pulse.

## What is scored

The six cameras are rigid on the cap, so at one moment the true overlap of any two is
known from the calibration. `sixcam.py overlap` prints it; 14 of the 15 pairs overlap by
30 % or more, the two side cameras (2 and 3) barely do.

* **pair R@K**: query camera i at moment t, database all sampled frames of camera j; a hit
  if the frame of the same moment is in the top K. Frames within `--guard` seconds of the
  query are left out of the database.
* **rig R@K**: the same with the five other cameras as one database.
* **rank corr / partner / AUC**: does the similarity at one moment follow the calibrated overlap.

Things to know when reading the numbers:

* The cameras look down at the wearer, whose body fills a good part of every picture at
  every moment. Methods that key on it will confuse moments.
* A place visited twice counts as a miss the second time: the take has no poses to say otherwise.
* The two side cameras are mounted turned by 90 degrees. Frames are turned upright before
  description; `--as-recorded` switches that off.
* Pictures are fisheye and are used as recorded, not straightened.
* BoW and VLAD learn their dictionary from the take itself. The learned methods use their
  published weights.
