import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
import json
import shutil
import traceback

from PIL import Image, ImageTk, ImageOps

from detection import PhotoDetector
from image_processing import crop_perspective, auto_enhance, apply_adjustments
from batch_manager import BatchItem, process_batch
from dataset_manager import CorrectionDataset

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "cropped"
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR.mkdir(exist_ok=True)
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class SmartPhotoCropper:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Photo Cropper V2")
        self.root.geometry("1380x900")
        self.root.minsize(1050, 700)

        self.detector = PhotoDetector(BASE_DIR / "models" / "trainer2.onnx")
        self.dataset = CorrectionDataset(DATASET_DIR)
        self.model_ready = False

        self.image_paths = []
        self.current_index = 0
        self.original_image = None
        self.corners = None
        self.photo = None
        self.preview_photo = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.dragging = None

        self.batch_items = []
        self.batch_index = 0
        self.batch_window = None
        self.batch_active = False

        self.enhance_window = None
        self.enhance_source = None
        self.enhance_result = None
        self.enhance_preview_photo = None
        self.adjustments = {
            "brightness": 0, "contrast": 0, "saturation": 0,
            "sharpness": 0, "warmth": 0, "exposure": 0,
            "denoise": 0
        }

        self._build_ui()
        self._load_model()

    def _build_ui(self):
        toolbar = ttk.Frame(self.root, padding=6)
        toolbar.pack(fill="x")
        buttons = [
            ("Open Photos", self.open_photos), ("Open Folder", self.open_folder),
            ("Previous", self.previous_image), ("Next", self.next_image),
            ("Auto Detect", self.auto_detect), ("Reset Corners", self.reset_corners),
            ("Rotate Left", lambda: self.rotate_image(-90)),
            ("Rotate Right", lambda: self.rotate_image(90)),
            ("Batch Review", self.start_batch), ("Enhance Photo", self.open_enhancer),
            ("Save Crop", self.save_single)
        ]
        for label, command in buttons:
            ttk.Button(toolbar, text=label, command=command).pack(side="left", padx=2)

        progress = ttk.Frame(self.root, padding=(10, 2))
        progress.pack(fill="x")
        self.progress_label = ttk.Label(progress, text="Ready")
        self.progress_label.pack(side="left")
        self.progress = ttk.Progressbar(progress, length=280, mode="determinate")
        self.progress.pack(side="right")

        body = ttk.Frame(self.root, padding=8)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True, padx=(0, 5))
        right = ttk.Frame(body)
        right.pack(side="right", fill="both", expand=True, padx=(5, 0))
        ttk.Label(left, text="ORIGINAL PHOTO  |  Drag the four red handles").pack(pady=4)
        ttk.Label(right, text="CROPPED PREVIEW").pack(pady=4)
        self.canvas = tk.Canvas(left, bg="#252525", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.preview_canvas = tk.Canvas(right, bg="#252525", highlightthickness=0)
        self.preview_canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.refresh_display)
        self.canvas.bind("<Button-1>", self.start_drag)
        self.canvas.bind("<B1-Motion>", self.drag_corner)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drag)
        self.status = ttk.Label(self.root, text="Loading AI model...", relief="sunken", anchor="w")
        self.status.pack(fill="x", side="bottom")

    def _load_model(self):
        try:
            self.detector.load()
            self.model_ready = True
            self.status.config(text="AI model ready. Open photographs to begin.")
        except Exception as exc:
            self.status.config(text=f"AI model unavailable: {exc}")
            messagebox.showwarning(
                "AI model unavailable",
                "The application can still be used for manual cropping.\n\n"
                f"Model details: {exc}\n\nCheck that models/trainer2.onnx exists "
                "and the requirements are installed."
            )

    def open_photos(self):
        if self.batch_active:
            return
        paths = filedialog.askopenfilenames(
            title="Select photographs",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff")]
        )
        if paths:
            self.image_paths = [Path(p) for p in paths]
            self.current_index = 0
            self.load_current_image()

    def open_folder(self):
        if self.batch_active:
            return
        folder = filedialog.askdirectory(title="Select photograph folder")
        if not folder:
            return
        self.image_paths = sorted(
            [p for p in Path(folder).iterdir()
             if p.is_file() and p.suffix.lower() in IMAGE_TYPES],
            key=lambda p: p.name.lower()
        )
        if not self.image_paths:
            messagebox.showinfo("No images", "No supported image files were found.")
            return
        self.current_index = 0
        self.load_current_image()

    @staticmethod
    def read_image(path):
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")

    def load_current_image(self):
        if not self.image_paths:
            return
        path = self.image_paths[self.current_index]
        try:
            self.original_image = self.read_image(path)
            self.corners = None
            self.display_original()
            self.auto_detect()
            self.status.config(text=f"{path.name} | {self.current_index + 1}/{len(self.image_paths)}")
        except Exception as exc:
            messagebox.showerror("Image error", f"Could not open {path.name}:\n{exc}")

    def auto_detect(self):
        if self.original_image is None:
            return
        try:
            corners, confidence = self.detector.detect(self.original_image)
            self.corners = corners
            self.refresh_display()
            self.update_preview()
            if corners is None:
                self.status.config(text="No photograph boundary detected. Set corners manually.")
            else:
                self.status.config(text=f"Detected photograph. Confidence: {confidence:.1%}")
        except Exception as exc:
            messagebox.showerror("Detection error", str(exc))

    def display_original(self):
        self.refresh_display()

    def refresh_display(self, event=None):
        self.canvas.delete("all")
        if self.original_image is None:
            return
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        iw, ih = self.original_image.size
        self.scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * self.scale)), max(1, int(ih * self.scale))
        self.offset_x, self.offset_y = (cw - nw) / 2, (ch - nh) / 2
        resized = self.original_image.resize((nw, nh), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized)
        self.canvas.create_image(self.offset_x, self.offset_y, anchor="nw", image=self.photo)
        if self.corners is not None:
            pts = [(self.offset_x + float(x) * self.scale,
                    self.offset_y + float(y) * self.scale) for x, y in self.corners]
            for i in range(4):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % 4]
                self.canvas.create_line(x1, y1, x2, y2, fill="#00ff66", width=3)
            for i, (x, y) in enumerate(pts):
                self.canvas.create_oval(x-8, y-8, x+8, y+8, fill="#ff3333", outline="white", width=2)
                self.canvas.create_text(x+12, y-12, text=str(i+1), fill="white")

    def start_drag(self, event):
        if self.original_image is None:
            return
        if self.corners is None:
            self.reset_corners()
        for i, (x, y) in enumerate(self.corners):
            sx, sy = self.offset_x + x*self.scale, self.offset_y + y*self.scale
            if ((event.x-sx)**2 + (event.y-sy)**2)**0.5 < 22:
                self.dragging = i
                break

    def drag_corner(self, event):
        if self.dragging is None or self.original_image is None:
            return
        x = max(0, min(self.original_image.width-1, (event.x-self.offset_x)/self.scale))
        y = max(0, min(self.original_image.height-1, (event.y-self.offset_y)/self.scale))
        self.corners[self.dragging] = [x, y]
        self.refresh_display()
        self.update_preview()
        if self.batch_active:
            self._store_current_batch_item()

    def stop_drag(self, event):
        self.dragging = None

    def reset_corners(self):
        if self.original_image is None:
            return
        w, h = self.original_image.size
        self.corners = [[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]
        self.refresh_display()
        self.update_preview()
        if self.batch_active:
            self._store_current_batch_item()

    def update_preview(self):
        self.preview_canvas.delete("all")
        if self.original_image is None or self.corners is None:
            return
        try:
            cropped = crop_perspective(self.original_image, self.corners)
        except Exception:
            return
        if cropped is None:
            return
        cw, ch = max(1, self.preview_canvas.winfo_width()), max(1, self.preview_canvas.winfo_height())
        w, h = cropped.size
        scale = min(cw/w, ch/h)
        preview = cropped.resize((max(1, int(w*scale)), max(1, int(h*scale))), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(preview)
        self.preview_canvas.create_image(cw/2, ch/2, image=self.preview_photo, anchor="center")

    def rotate_image(self, angle):
        if self.original_image is None:
            return
        self.original_image = self.original_image.rotate(angle, expand=True)
        self.corners = None
        self.auto_detect()

    def save_single(self):
        if self.batch_active or self.original_image is None or self.corners is None:
            messagebox.showwarning("No crop", "Load an image and select its four corners first.")
            return
        cropped = crop_perspective(self.original_image, self.corners)
        if cropped is None:
            messagebox.showwarning("Invalid crop", "The selected corners do not form a valid crop.")
            return
        path = filedialog.asksaveasfilename(
            initialdir=OUTPUT_DIR,
            initialfile=f"{self.image_paths[self.current_index].stem}_cropped.jpg" if self.image_paths else "cropped.jpg",
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")]
        )
        if path:
            cropped.save(path, quality=95 if str(path).lower().endswith((".jpg", ".jpeg")) else None)
            messagebox.showinfo("Saved", f"Saved photograph:\n{path}")

    # ---------------- BATCH PROCESSING + REVIEW ----------------

    def start_batch(self):
        if self.batch_active:
            return
        if not self.image_paths:
            messagebox.showwarning("No images", "Select photographs or open a folder first.")
            return
        if not self.model_ready:
            if not messagebox.askyesno(
                "Manual review only",
                "The AI model is unavailable. Process the images into the review gallery "
                "for manual corner selection anyway?"
            ):
                return

        total = len(self.image_paths)
        self.batch_items = []
        self.progress.configure(maximum=total, value=0)
        for i, path in enumerate(self.image_paths):
            self.progress_label.config(text=f"Processing {i+1}/{total}: {path.name}")
            self.root.update_idletasks()
            item = BatchItem(path=path)
            try:
                image = self.read_image(path)
                item.image = image
                if self.model_ready:
                    corners, confidence = self.detector.detect(image)
                    item.corners = corners
                    item.confidence = confidence
                    item.status = "AI Detected" if corners is not None else "Needs Manual Correction"
                else:
                    item.status = "Needs Manual Correction"
            except Exception as exc:
                item.status = "Load Error"
                item.error = str(exc)
            self.batch_items.append(item)
            self.progress.configure(value=i+1)
            self.root.update_idletasks()

        self.progress_label.config(text=f"Processed {total} files. Ready for review.")
        self.open_batch_gallery()

    def open_batch_gallery(self):
        if not self.batch_items:
            return
        self.batch_active = True
        self.batch_index = 0
        win = tk.Toplevel(self.root)
        self.batch_window = win
        win.title("Batch Review Gallery")
        win.geometry("560x390")
        win.transient(self.root)
        win.protocol("WM_DELETE_WINDOW", self.close_batch_gallery)

        ttk.Label(win, text="BATCH REVIEW GALLERY", font=("Arial", 15, "bold")).pack(pady=(16, 8))
        self.gallery_name = ttk.Label(win, text="", wraplength=500)
        self.gallery_name.pack(pady=4)
        self.gallery_status = ttk.Label(win, text="", font=("Arial", 11, "bold"))
        self.gallery_status.pack(pady=4)
        self.gallery_count = ttk.Label(win, text="")
        self.gallery_count.pack(pady=4)
        self.gallery_error = ttk.Label(win, text="", foreground="red", wraplength=500)
        self.gallery_error.pack(pady=4)

        nav = ttk.Frame(win)
        nav.pack(pady=14)
        ttk.Button(nav, text="◀ Previous", command=self.gallery_previous).pack(side="left", padx=5)
        ttk.Button(nav, text="Next ▶", command=self.gallery_next).pack(side="left", padx=5)

        actions = ttk.Frame(win)
        actions.pack(pady=8)
        ttk.Button(actions, text="Approve", command=self.approve_item).pack(side="left", padx=5)
        ttk.Button(actions, text="Reject", command=self.reject_item).pack(side="left", padx=5)
        ttk.Button(actions, text="Save Approved", command=self.save_approved).pack(side="left", padx=5)
        ttk.Button(win, text="Close Gallery", command=self.close_batch_gallery).pack(pady=8)
        self.show_batch_item()

    def _store_current_batch_item(self):
        if not self.batch_active or not self.batch_items:
            return
        item = self.batch_items[self.batch_index]
        item.image = self.original_image
        item.corners = [list(map(float, p)) for p in self.corners] if self.corners is not None else None

    def show_batch_item(self):
        item = self.batch_items[self.batch_index]
        self.original_image = item.image
        self.corners = [list(p) for p in item.corners] if item.corners is not None else None
        self.dragging = None
        self.refresh_display()
        self.update_preview()
        self.gallery_name.config(text=item.path.name)
        self.gallery_status.config(text=f"Status: {item.status}")
        self.gallery_count.config(text=f"Image {self.batch_index+1} of {len(self.batch_items)}")
        detail = item.error or (f"AI confidence: {item.confidence:.1%}" if item.confidence is not None else "")
        self.gallery_error.config(text=detail)
        self.status.config(text=f"Batch review: {item.path.name}")

    def gallery_previous(self):
        self._store_current_batch_item()
        if self.batch_index > 0:
            self.batch_index -= 1
            self.show_batch_item()

    def gallery_next(self):
        self._store_current_batch_item()
        if self.batch_index < len(self.batch_items)-1:
            self.batch_index += 1
            self.show_batch_item()

    def approve_item(self):
        self._store_current_batch_item()
        item = self.batch_items[self.batch_index]
        if item.image is None or item.corners is None:
            messagebox.showwarning("Corners required", "This image needs valid corners before approval.")
            return
        cropped = crop_perspective(item.image, item.corners)
        if cropped is None:
            messagebox.showwarning("Invalid crop", "Adjust the four corners and try again.")
            return
        item.status = "Approved"
        self.gallery_status.config(text="Status: Approved")
        self.status.config(text=f"Approved: {item.path.name}")

    def reject_item(self):
        item = self.batch_items[self.batch_index]
        item.status = "Rejected"
        self.gallery_status.config(text="Status: Rejected")
        self.status.config(text=f"Rejected: {item.path.name}")

    def save_approved(self):
        self._store_current_batch_item()
        approved = [x for x in self.batch_items if x.status == "Approved"]
        if not approved:
            messagebox.showinfo("Nothing approved", "Approve at least one photograph before saving.")
            return
        if not messagebox.askyesno("Save approved", f"Save {len(approved)} approved photographs?"):
            return
        saved, failed = 0, []
        for item in approved:
            try:
                cropped = crop_perspective(item.image, item.corners)
                if cropped is None:
                    raise ValueError("Invalid crop geometry")
                output = self._unique_output_path(item.path.stem)
                cropped.save(output, format="JPEG", quality=95)
                item.output_path = str(output)
                saved += 1
                self.dataset.record(item, cropped=None)
            except Exception as exc:
                failed.append(f"{item.path.name}: {exc}")
        messagebox.showinfo(
            "Batch save result",
            f"Saved: {saved}\nFailed: {len(failed)}\n\n"
            + ("\n".join(failed[:8]) if failed else f"Output folder:\n{OUTPUT_DIR}")
        )
        self.progress_label.config(text=f"Batch save: {saved} saved, {len(failed)} failed.")

    def _unique_output_path(self, stem):
        candidate = OUTPUT_DIR / f"{stem}_cropped.jpg"
        n = 1
        while candidate.exists():
            candidate = OUTPUT_DIR / f"{stem}_cropped_{n}.jpg"
            n += 1
        return candidate

    def close_batch_gallery(self):
        self._store_current_batch_item()
        self.batch_active = False
        if self.batch_window:
            self.batch_window.destroy()
            self.batch_window = None
        self.original_image = None
        self.corners = None
        self.canvas.delete("all")
        self.preview_canvas.delete("all")
        self.status.config(text="Batch gallery closed. Open photographs to continue.")

    # ---------------- ENHANCEMENT ----------------

    def open_enhancer(self):
        if self.original_image is None or self.corners is None:
            messagebox.showwarning("No crop", "Load an image and detect or set its corners first.")
            return
        if self.batch_active:
            messagebox.showinfo("Batch review", "Finish or close batch review before opening enhancement.")
            return
        crop = crop_perspective(self.original_image, self.corners)
        if crop is None:
            messagebox.showwarning("Invalid crop", "The selected corners do not form a valid crop.")
            return
        self.enhance_source = crop.copy()
        self.enhance_result = crop.copy()
        self.adjustments = {
            "brightness": 0, "contrast": 0, "saturation": 0,
            "sharpness": 0, "warmth": 0, "exposure": 0, "denoise": 0
        }
        self._build_enhancer_window()

    def _build_enhancer_window(self):
        if self.enhance_window and self.enhance_window.winfo_exists():
            self.enhance_window.destroy()
        win = tk.Toplevel(self.root)
        self.enhance_window = win
        win.title("Photo Enhancement Studio")
        win.geometry("900x700")
        win.transient(self.root)

        ttk.Label(win, text="PHOTO ENHANCEMENT STUDIO", font=("Arial", 15, "bold")).pack(pady=10)
        preview = ttk.Frame(win)
        preview.pack(fill="both", expand=True, padx=10, pady=5)
        self.enhance_canvas = tk.Canvas(preview, bg="#252525", height=330)
        self.enhance_canvas.pack(fill="both", expand=True)

        controls = ttk.Frame(win, padding=8)
        controls.pack(fill="x")
        self.slider_vars = {}
        ranges = {
            "brightness": (-100, 100), "contrast": (-100, 100),
            "saturation": (-100, 100), "sharpness": (-100, 100),
            "warmth": (-100, 100), "exposure": (-100, 100),
            "denoise": (0, 10)
        }
        for name, (lo, hi) in ranges.items():
            row = ttk.Frame(controls)
            row.pack(fill="x", pady=1)
            ttk.Label(row, text=name.title(), width=13).pack(side="left")
            var = tk.DoubleVar(value=0)
            self.slider_vars[name] = var
            ttk.Scale(row, from_=lo, to=hi, variable=var,
                      command=lambda value, key=name: self._slider_changed(key, value)).pack(side="left", fill="x", expand=True, padx=6)
            ttk.Label(row, textvariable=var, width=6).pack(side="right")

        actions = ttk.Frame(win, padding=8)
        actions.pack()
        ttk.Button(actions, text="Auto Enhance", command=self._auto_enhance).pack(side="left", padx=4)
        ttk.Button(actions, text="Reset", command=self._reset_enhancement).pack(side="left", padx=4)
        ttk.Button(actions, text="Save Enhanced Copy", command=self._save_enhanced).pack(side="left", padx=4)
        ttk.Button(actions, text="Close", command=win.destroy).pack(side="left", padx=4)
        self._render_enhance_preview()

    def _slider_changed(self, key, value):
        self.adjustments[key] = float(value)
        self._rebuild_enhancement()

    def _rebuild_enhancement(self):
        if self.enhance_source is None:
            return
        self.enhance_result = apply_adjustments(self.enhance_source, self.adjustments)
        self._render_enhance_preview()

    def _auto_enhance(self):
        if self.enhance_source is None:
            return
        self.enhance_result = auto_enhance(self.enhance_source)
        # Auto result becomes the new working base; sliders can fine-tune it.
        self.enhance_source = self.enhance_result.copy()
        for key in self.adjustments:
            self.adjustments[key] = 0
            self.slider_vars[key].set(0)
        self._render_enhance_preview()

    def _reset_enhancement(self):
        if self.enhance_source is None:
            return
        self.enhance_result = self.enhance_source.copy()
        for key in self.adjustments:
            self.adjustments[key] = 0
            self.slider_vars[key].set(0)
        self._render_enhance_preview()

    def _render_enhance_preview(self):
        if not hasattr(self, "enhance_canvas") or self.enhance_result is None:
            return
        self.enhance_canvas.delete("all")
        self.enhance_canvas.update_idletasks()
        cw, ch = max(1, self.enhance_canvas.winfo_width()), max(1, self.enhance_canvas.winfo_height())
        w, h = self.enhance_result.size
        scale = min(cw/w, ch/h)
        view = self.enhance_result.resize((max(1, int(w*scale)), max(1, int(h*scale))), Image.Resampling.LANCZOS)
        self.enhance_preview_photo = ImageTk.PhotoImage(view)
        self.enhance_canvas.create_image(cw/2, ch/2, image=self.enhance_preview_photo, anchor="center")

    def _save_enhanced(self):
        if self.enhance_result is None:
            return
        path = filedialog.asksaveasfilename(
            initialdir=OUTPUT_DIR, initialfile="enhanced_photo.jpg",
            defaultextension=".jpg", filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")]
        )
        if path:
            suffix = Path(path).suffix.lower()
            if suffix in (".jpg", ".jpeg"):
                self.enhance_result.save(path, quality=95)
            else:
                self.enhance_result.save(path)
            messagebox.showinfo("Saved", f"Enhanced copy saved:\n{path}")

    # ---------------- NAVIGATION ----------------

    def previous_image(self):
        if self.batch_active:
            return
        if self.current_index > 0:
            self.current_index -= 1
            self.load_current_image()

    def next_image(self):
        if self.batch_active:
            return
        if self.current_index < len(self.image_paths)-1:
            self.current_index += 1
            self.load_current_image()


if __name__ == "__main__":
    root = tk.Tk()
    app = SmartPhotoCropper(root)
    root.mainloop()
