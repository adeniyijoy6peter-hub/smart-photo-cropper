Smart Photo Cropper V2 (development build)

A Windows desktop photo-cropping application using Tkinter, OpenCV, Pillow and an Ultralytics OBB ONNX model.

Included in this development build

- Open multiple images or a folder.
- Existing ONNX model integration through "models/trainer2.onnx".
- Automatic photograph-boundary detection.
- Manual four-corner adjustment and perspective correction.
- Batch review with Approve / Reject.
- Failed detections remain in the review process for manual correction.
- Collision-safe JPEG output naming.
- Conservative automatic enhancement and manual adjustment sliders.
- JSON records of approved human-reviewed corner coordinates.

Project structure

smart_photo_cropper_v2/
  cropper.py
  detection.py
  image_processing.py
  batch_manager.py
  dataset_manager.py
  requirements.txt
  README.md
  models/
    trainer2.onnx   # copy your existing model here
  input/
  cropped/
  dataset/
    corrections/

Setup on Windows

1. Install Python. Use a Python version supported by the installed packages.

2. Open Command Prompt in this project folder.

3. Install dependencies:
   
   "python -m pip install -r requirements.txt"

4. Copy your existing "trainer2.onnx" into "models".

5. Run:
   
   "python cropper.py"

Important

- The application does not modify source photographs.
- Batch processing does not save automatically. Only approved photographs are saved.
- The enhancement editor works on a separate crop copy.
- Auto enhancement is a conservative image-processing routine, not generative restoration.
- Correction JSON files are collected for future dataset preparation. This version does not train a model.
- This is a development build. It has not yet been tested on the target Windows laptop. Test with copies of sample photographs before relying on it for important work.
- Keep a backup of the currently working project before replacing any files.
