import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageOps
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "trainer2.onnx"
OUTPUT_DIR = BASE_DIR / "cropped"

OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SmartPhotoCropper:

    def __init__(self, root):
        self.root = root
        self.root.title("Smart Photo Cropper")
        self.root.geometry("1250x800")
        self.root.minsize(900, 600)

        self.model = None
        self.image_paths = []
        self.current_index = 0

        self.original_image = None
        self.corners = None
        self.photo = None
        self.preview_photo = None

        self.scale = 1
        self.offset_x = 0
        self.offset_y = 0
        self.dragging = None

        self.build_interface()
        self.load_model()

    # ---------------- INTERFACE ----------------

    def build_interface(self):

        toolbar = tk.Frame(self.root, pady=8)
        toolbar.pack(fill="x")

        buttons = [
            ("Open Photos", self.open_photos),
            ("Open Folder", self.open_folder),
            ("Previous", self.previous_image),
            ("Next", self.next_image),
            ("Auto Detect", self.auto_detect),
            ("Reset Corners", self.reset_detection),
            ("Rotate Left", lambda: self.rotate_image(-90)),
            ("Rotate Right", lambda: self.rotate_image(90)),
            ("BATCH PROCESS", self.batch_process),
            ("Save Crop", self.save_crop)
        ]

        for text, command in buttons:
            tk.Button(
                toolbar,
                text=text,
                command=command,
                padx=7,
                pady=7
            ).pack(side="left", padx=2)

        progress_frame = tk.Frame(self.root, padx=10, pady=5)
        progress_frame.pack(fill="x")

        self.progress_label = tk.Label(
            progress_frame,
            text="Batch progress: Waiting"
        )
        self.progress_label.pack(side="left")

        self.progress = ttk.Progressbar(
            progress_frame,
            orient="horizontal",
            mode="determinate",
            length=300
        )
        self.progress.pack(side="right", padx=10)

        body = tk.Frame(self.root)
        body.pack(fill="both", expand=True, padx=10, pady=5)

        left = tk.Frame(body)
        left.pack(side="left", fill="both", expand=True)

        right = tk.Frame(body)
        right.pack(side="right", fill="both", expand=True)

        tk.Label(
            left,
            text="ORIGINAL PHOTO - DRAG THE CORNERS",
            font=("Arial", 11, "bold")
        ).pack(pady=5)

        tk.Label(
            right,
            text="CROPPED PREVIEW",
            font=("Arial", 11, "bold")
        ).pack(pady=5)

        self.canvas = tk.Canvas(left, bg="#252525")
        self.canvas.pack(fill="both", expand=True)

        self.preview_canvas = tk.Canvas(right, bg="#252525")
        self.preview_canvas.pack(fill="both", expand=True)

        self.canvas.bind("<Configure>", self.refresh_display)
        self.canvas.bind("<Button-1>", self.start_drag)
        self.canvas.bind("<B1-Motion>", self.drag_corner)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drag)

        self.status = tk.Label(
            self.root,
            text="Loading application...",
            anchor="w",
            relief="sunken",
            padx=10
        )
        self.status.pack(fill="x", side="bottom")

    # ---------------- MODEL ----------------

    def load_model(self):

        try:
            self.status.config(text="Loading AI model...")
            self.root.update_idletasks()

            self.model = YOLO(str(MODEL_PATH))

            self.status.config(
                text="AI model ready. Open photographs to begin."
            )

        except Exception as error:
            messagebox.showerror("Model Error", str(error))

    # ---------------- INPUT ----------------

    def open_photos(self):

        files = filedialog.askopenfilenames(
            title="Select photographs",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*")
            ]
        )

        if files:
            self.image_paths = [Path(f) for f in files]
            self.current_index = 0
            self.load_current_image()

    def open_folder(self):

        folder = filedialog.askdirectory(
            title="Select folder containing photographs"
        )

        if not folder:
            return

        folder = Path(folder)

        self.image_paths = sorted(
            [
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_TYPES
            ]
        )

        self.current_index = 0

        if not self.image_paths:
            messagebox.showinfo(
                "No Photographs",
                "No supported image files were found in this folder."
            )
            return

        self.load_current_image()

        self.status.config(
            text=f"Loaded {len(self.image_paths)} photographs."
        )

    # ---------------- LOAD IMAGE ----------------

    def load_current_image(self):

        if not self.image_paths:
            return

        path = self.image_paths[self.current_index]

        try:
            image = Image.open(path)
            image = ImageOps.exif_transpose(image).convert("RGB")

            self.original_image = image
            self.corners = None

            self.display_original()
            self.auto_detect()

            self.status.config(
                text=f"{path.name} | "
                     f"{self.current_index + 1} of "
                     f"{len(self.image_paths)}"
            )

        except Exception as error:
            messagebox.showerror("Image Error", str(error))

    # ---------------- DETECTION ----------------

    def order_corners(self, points):

        points = np.array(points, dtype=np.float32)
        center = np.mean(points, axis=0)

        angles = np.arctan2(
            points[:, 1] - center[1],
            points[:, 0] - center[0]
        )

        ordered = points[np.argsort(angles)]

        start = np.argmin(ordered[:, 0] + ordered[:, 1])

        return np.roll(ordered, -start, axis=0).astype(np.float32)

    def detect_photo(self, image):

        if self.model is None:
            return None, None

        array = np.array(image)

        results = self.model.predict(
            source=array,
            conf=0.25,
            verbose=False
        )

        result = results[0]

        if result.obb is None or len(result.obb) == 0:
            return None, None

        confidences = result.obb.conf.cpu().numpy()
        best = int(np.argmax(confidences))

        points = result.obb.xyxyxyxy.cpu().numpy()[best]

        return self.order_corners(points), float(confidences[best])

    def auto_detect(self):

        if self.original_image is None:
            return

        try:
            self.status.config(text="Detecting photograph...")
            self.root.update_idletasks()

            corners, confidence = self.detect_photo(
                self.original_image
            )

            self.corners = corners

            self.refresh_display()
            self.update_preview()

            if corners is None:
                self.status.config(
                    text="No photograph detected. Select corners manually."
                )
            else:
                self.status.config(
                    text=f"Detected successfully. Confidence: "
                         f"{confidence:.1%}. Adjust corners if needed."
                )

        except Exception as error:
            messagebox.showerror("Detection Error", str(error))

    # ---------------- DISPLAY ----------------

    def display_original(self):
        self.refresh_display()

    def refresh_display(self, event=None):

        if self.original_image is None:
            return

        self.canvas.delete("all")

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()

        if cw < 10 or ch < 10:
            return

        iw, ih = self.original_image.size

        self.scale = min(cw / iw, ch / ih)

        nw = int(iw * self.scale)
        nh = int(ih * self.scale)

        self.offset_x = (cw - nw) / 2
        self.offset_y = (ch - nh) / 2

        resized = self.original_image.resize(
            (nw, nh),
            Image.Resampling.LANCZOS
        )

        self.photo = ImageTk.PhotoImage(resized)

        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            anchor="nw",
            image=self.photo
        )

        if self.corners is not None:
            self.draw_corners()

    def draw_corners(self):

        points = []

        for x, y in self.corners:
            points.append((
                self.offset_x + x * self.scale,
                self.offset_y + y * self.scale
            ))

        for i in range(4):
            x1, y1 = points[i]
            x2, y2 = points[(i + 1) % 4]

            self.canvas.create_line(
                x1, y1, x2, y2,
                fill="#00ff66",
                width=3
            )

        for i, (x, y) in enumerate(points):

            self.canvas.create_oval(
                x - 8, y - 8,
                x + 8, y + 8,
                fill="#ff3333",
                outline="white",
                width=2
            )

            self.canvas.create_text(
                x + 12, y - 12,
                text=str(i + 1),
                fill="white"
            )

    # ---------------- MANUAL CORNERS ----------------

    def start_drag(self, event):

        if self.original_image is None:
            return

        if self.corners is None:
            self.reset_detection()

        for i, (x, y) in enumerate(self.corners):

            sx = self.offset_x + x * self.scale
            sy = self.offset_y + y * self.scale

            distance = (
                (event.x - sx) ** 2 +
                (event.y - sy) ** 2
            ) ** 0.5

            if distance < 20:
                self.dragging = i
                return

    def drag_corner(self, event):

        if self.dragging is None:
            return

        x = (event.x - self.offset_x) / self.scale
        y = (event.y - self.offset_y) / self.scale

        x = max(0, min(self.original_image.width - 1, x))
        y = max(0, min(self.original_image.height - 1, y))

        self.corners[self.dragging] = [x, y]

        self.refresh_display()
        self.update_preview()

    def stop_drag(self, event):
        self.dragging = None

    def reset_detection(self):

        if self.original_image is None:
            return

        w, h = self.original_image.size

        self.corners = np.array([
            [0, 0],
            [w - 1, 0],
            [w - 1, h - 1],
            [0, h - 1]
        ], dtype=np.float32)

        self.refresh_display()
        self.update_preview()

    # ---------------- CROP ----------------

    def get_cropped_image(self, image=None, corners=None):

        image = image or self.original_image
        corners = corners if corners is not None else self.corners

        if image is None or corners is None:
            return None

        tl, tr, br, bl = corners

        width = int(max(
            np.linalg.norm(br - bl),
            np.linalg.norm(tr - tl)
        ))

        height = int(max(
            np.linalg.norm(tr - br),
            np.linalg.norm(tl - bl)
        ))

        if width < 2 or height < 2:
            return None

        source = np.array(
            [tl, tr, br, bl],
            dtype=np.float32
        )

        destination = np.array([
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1]
        ], dtype=np.float32)

        matrix = cv2.getPerspectiveTransform(
            source, destination
        )

        result = cv2.warpPerspective(
            np.array(image),
            matrix,
            (width, height)
        )

        return Image.fromarray(result)

    # ---------------- PREVIEW ----------------

    def update_preview(self):

        self.preview_canvas.delete("all")

        cropped = self.get_cropped_image()

        if cropped is None:
            return

        cw = self.preview_canvas.winfo_width()
        ch = self.preview_canvas.winfo_height()

        if cw < 10 or ch < 10:
            return

        w, h = cropped.size

        scale = min(cw / w, ch / h)

        resized = cropped.resize((
            max(1, int(w * scale)),
            max(1, int(h * scale))
        ), Image.Resampling.LANCZOS)

        self.preview_photo = ImageTk.PhotoImage(resized)

        self.preview_canvas.create_image(
            cw / 2, ch / 2,
            image=self.preview_photo,
            anchor="center"
        )

    # ---------------- ROTATION ----------------

    def rotate_image(self, angle):

        if self.original_image is None:
            return

        self.original_image = self.original_image.rotate(
            angle, expand=True
        )

        self.corners = None

        self.display_original()
        self.auto_detect()

    # ---------------- SAVE SINGLE ----------------

    def save_crop(self):

        cropped = self.get_cropped_image()

        if cropped is None:
            messagebox.showwarning(
                "No Crop",
                "Select the photograph corners first."
            )
            return

        name = self.image_paths[self.current_index].stem

        path = filedialog.asksaveasfilename(
            initialdir=OUTPUT_DIR,
            initialfile=f"{name}_cropped.jpg",
            defaultextension=".jpg",
            filetypes=[
                ("JPEG", "*.jpg"),
                ("PNG", "*.png")
            ]
        )

        if path:
            cropped.save(path)
            messagebox.showinfo("Saved", "Photograph saved successfully.")

    # ---------------- BATCH PROCESSING ----------------

    def batch_process(self):

        if not self.image_paths:
            messagebox.showwarning(
                "No Images",
                "First select multiple photographs or open a folder."
            )
            return

        if self.model is None:
            messagebox.showerror(
                "Model Missing",
                "The AI model has not loaded."
            )
            return

        total = len(self.image_paths)
        successful = 0
        skipped = 0

        self.progress["maximum"] = total
        self.progress["value"] = 0

        self.status.config(text="Batch processing started...")
        self.root.update_idletasks()

        for index, path in enumerate(self.image_paths):

            try:
                self.progress_label.config(
                    text=f"Processing {index + 1} of {total}: {path.name}"
                )
                self.root.update_idletasks()

                image = Image.open(path)
                image = ImageOps.exif_transpose(image).convert("RGB")

                corners, confidence = self.detect_photo(image)

                if corners is None:
                    skipped += 1
                else:
                    cropped = self.get_cropped_image(image, corners)

                    if cropped is None:
                        skipped += 1
                    else:
                        output_path = OUTPUT_DIR / f"{path.stem}_cropped.jpg"

                        cropped.save(output_path, quality=95)
                        successful += 1

            except Exception as error:
                print(f"Skipped {path.name}: {error}")
                skipped += 1

            self.progress["value"] = index + 1
            self.root.update_idletasks()

        self.progress_label.config(
            text=f"Completed: {successful} saved, {skipped} skipped."
        )

        self.status.config(
            text="Batch processing completed."
        )

        messagebox.showinfo(
            "Batch Processing Complete",
            f"Total photographs: {total}\n\n"
            f"Successfully cropped: {successful}\n"
            f"Skipped: {skipped}\n\n"
            f"Saved in:\n{OUTPUT_DIR}"
        )

    # ---------------- NAVIGATION ----------------

    def previous_image(self):

        if self.current_index > 0:
            self.current_index -= 1
            self.load_current_image()

    def next_image(self):

        if self.current_index < len(self.image_paths) - 1:
            self.current_index += 1
            self.load_current_image()


if __name__ == "__main__":

    root = tk.Tk()
    app = SmartPhotoCropper(root)
    root.mainloop()
