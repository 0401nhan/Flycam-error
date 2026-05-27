from __future__ import annotations

import shutil
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk
import yaml


ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_CLASSES = ["HS", "HC", "HCM", "BD", "BG"]
NO_DEFECT_OPTION = "OK"
MAX_BACK_STEPS = 3
CLASS_DESCRIPTIONS = {
    "HS": "Hot Spot",
    "HC": "Hot Cell",
    "HCM": "Hot Cell Muti",
    "BD": "Bypass Diode",
    "BG": "Broken Glass",
}


def ensure_dataset_dirs() -> None:
    for split in ("train", "test"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "labels" / "unknown").mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "unknown").mkdir(parents=True, exist_ok=True)


def load_data_yaml() -> dict:
    if not DATA_YAML.exists():
        return {}
    with DATA_YAML.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def normalize_names(raw_names) -> list[str]:
    if isinstance(raw_names, dict):
        return [str(raw_names[key]) for key in sorted(raw_names, key=lambda item: int(item))]
    if isinstance(raw_names, list):
        return [str(name) for name in raw_names]
    return DEFAULT_CLASSES.copy()


def load_classes() -> list[str]:
    data = load_data_yaml()
    classes = normalize_names(data.get("names"))
    return classes or DEFAULT_CLASSES.copy()


def write_data_yaml(classes: list[str]) -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data_yaml()
    data["path"] = "dataset"
    data["train"] = "images/train"
    data["val"] = "images/test"
    data["test"] = "images/test"
    data["names"] = {index: name for index, name in enumerate(classes)}
    with DATA_YAML.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, allow_unicode=True, sort_keys=False)


def class_display_name(class_name: str) -> str:
    description = CLASS_DESCRIPTIONS.get(class_name)
    if not description:
        return class_name
    return f"{class_name} - {description}"


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for number in range(1, 10_000):
        candidate = path.with_name(f"{path.stem}_{number}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Cannot create unique file name for {path}")


def list_image_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        (path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )


class LabelTool(tk.Tk):
    def __init__(self) -> None:
        super().__init__()

        ensure_dataset_dirs()
        self.classes = load_classes()
        write_data_yaml(self.classes)

        self.title("YOLO Image Label Tool")
        self.geometry("1280x820")
        self.minsize(960, 640)

        self.image_path: Path | None = None
        self.image: Image.Image | None = None
        self.tk_image: ImageTk.PhotoImage | None = None
        self.display_scale = 1.0
        self.image_offset = (0, 0)
        self.boxes: list[dict] = []
        self.drag_start: tuple[float, float] | None = None
        self.drag_current: tuple[float, float] | None = None
        self.selected_index: int | None = None
        self.folder_path = DATASET_DIR / "unknown"
        self.image_files: list[Path] = []
        self.current_image_index = -1
        self.save_history: list[dict] = []

        self.class_var = tk.StringVar()
        self.image_counter_var = tk.StringVar(value="0/0")
        self.status_var = tk.StringVar(value="Loading dataset/unknown...")
        self.remove_unknown_var = tk.BooleanVar(value=False)

        self._build_ui()
        self._refresh_class_combo()
        self.load_unknown_folder()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(self, padding=(10, 8))
        toolbar.grid(row=0, column=0, sticky="ew")
        toolbar.columnconfigure(9, weight=1)

        ttk.Button(toolbar, text="Load Unknown", command=self.load_unknown_folder).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(toolbar, text="Open Folder", command=self.open_folder).grid(row=0, column=1, padx=(0, 8))
        ttk.Button(toolbar, text="Open Image", command=self.open_image).grid(row=0, column=2, padx=(0, 12))
        ttk.Button(toolbar, text="Prev", command=self.previous_image).grid(row=0, column=3, padx=(0, 6))
        ttk.Button(toolbar, text="Next", command=self.next_image).grid(row=0, column=4, padx=(0, 10))
        ttk.Label(toolbar, textvariable=self.image_counter_var).grid(row=0, column=5, sticky="w")

        ttk.Label(toolbar, text="Error type").grid(row=1, column=0, padx=(0, 6), pady=(8, 0), sticky="w")
        self.class_combo = ttk.Combobox(toolbar, textvariable=self.class_var, state="readonly", width=24)
        self.class_combo.grid(row=1, column=1, padx=(0, 8), pady=(8, 0), sticky="w")

        ttk.Button(toolbar, text="Undo Box", command=self.undo_box).grid(row=1, column=2, padx=(0, 6), pady=(8, 0))
        ttk.Button(toolbar, text="Delete Selected", command=self.delete_selected_box).grid(row=1, column=3, padx=(0, 6), pady=(8, 0))
        ttk.Button(toolbar, text="Clear Boxes", command=self.clear_boxes).grid(row=1, column=4, padx=(0, 6), pady=(8, 0))

        body = ttk.Frame(self)
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(body, bg="#151515", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        self.canvas.bind("<Configure>", lambda _event: self.redraw())

        panel = ttk.Frame(body, padding=(10, 10), width=300)
        panel.grid(row=0, column=1, sticky="ns")
        panel.grid_propagate(False)
        panel.rowconfigure(1, weight=1)

        ttk.Label(panel, text="YOLO boxes").grid(row=0, column=0, sticky="w")
        self.box_list = tk.Listbox(panel, height=18, exportselection=False)
        self.box_list.grid(row=1, column=0, sticky="nsew", pady=(6, 10))
        self.box_list.bind("<<ListboxSelect>>", self.on_box_select)

        ttk.Button(panel, text="Set Selected Type", command=self.set_selected_type).grid(row=2, column=0, sticky="ew", pady=(0, 8))
        ttk.Checkbutton(
            panel,
            text="Remove original from unknown after save",
            variable=self.remove_unknown_var,
        ).grid(row=3, column=0, sticky="w", pady=(0, 12))

        save_frame = ttk.Frame(panel)
        save_frame.grid(row=4, column=0, sticky="ew")
        save_frame.columnconfigure(0, weight=1)
        save_frame.columnconfigure(1, weight=1)
        save_frame.columnconfigure(2, weight=1)
        ttk.Button(save_frame, text="Training", command=lambda: self.save_split("train")).grid(row=0, column=0, sticky="ew", padx=(0, 4))
        ttk.Button(save_frame, text="Test", command=lambda: self.save_split("test")).grid(row=0, column=1, sticky="ew", padx=(4, 4))
        ttk.Button(save_frame, text="Back", command=self.undo_last_save).grid(row=0, column=2, sticky="ew", padx=(4, 0))

        ttk.Label(
            panel,
            text="Drag on the image to mark a defect. Labels are saved in YOLO format.",
            wraplength=270,
            foreground="#555555",
        ).grid(row=5, column=0, sticky="ew", pady=(16, 0))

        status = ttk.Label(self, textvariable=self.status_var, anchor="w", padding=(10, 6))
        status.grid(row=2, column=0, sticky="ew")

    def _refresh_class_combo(self) -> None:
        values = [NO_DEFECT_OPTION]
        values.extend(f"{index}: {class_display_name(name)}" for index, name in enumerate(self.classes))
        self.class_combo["values"] = values
        if values and self.class_var.get() not in values:
            self.class_var.set(values[0])

    def selected_is_no_defect(self) -> bool:
        return self.class_var.get() == NO_DEFECT_OPTION

    def selected_class_id(self) -> int:
        value = self.class_var.get()
        try:
            return int(value.split(":", 1)[0])
        except (ValueError, IndexError):
            return 0

    def update_image_counter(self) -> None:
        total = len(self.image_files)
        if total <= 0 or self.current_image_index < 0:
            self.image_counter_var.set("0/0")
            return
        self.image_counter_var.set(f"{self.current_image_index + 1}/{total}")

    def load_unknown_folder(self) -> None:
        self.load_folder(DATASET_DIR / "unknown")

    def open_folder(self) -> None:
        folder_path = filedialog.askdirectory(
            title="Open image folder",
            initialdir=str(DATASET_DIR / "unknown"),
        )
        if not folder_path:
            return
        self.load_folder(Path(folder_path))

    def load_folder(self, folder: Path) -> None:
        self.folder_path = folder
        self.image_files = list_image_files(folder)
        self.current_image_index = -1
        if not self.image_files:
            self.image_path = None
            self.image = None
            self.tk_image = None
            self.boxes.clear()
            self.selected_index = None
            self.update_image_counter()
            self.refresh_box_list()
            self.redraw()
            self.status_var.set(f"No images found in {folder}.")
            return
        self.load_image_at(0)

    def load_image_at(self, index: int) -> None:
        if not self.image_files:
            self.update_image_counter()
            return
        self.current_image_index = max(0, min(index, len(self.image_files) - 1))
        self.load_image(self.image_files[self.current_image_index])

    def previous_image(self) -> None:
        if not self.image_files:
            return
        self.load_image_at(self.current_image_index - 1)

    def next_image(self) -> None:
        if not self.image_files:
            return
        if self.current_image_index >= len(self.image_files) - 1:
            self.status_var.set("Already at the last image in this folder.")
            return
        self.load_image_at(self.current_image_index + 1)

    def open_image(self) -> None:
        initial_dir = DATASET_DIR / "unknown"
        file_path = filedialog.askopenfilename(
            title="Open image",
            initialdir=str(initial_dir if initial_dir.exists() else ROOT_DIR),
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not file_path:
            return
        path = Path(file_path)
        self.folder_path = path.parent
        self.image_files = [path]
        self.current_image_index = 0
        self.load_image(path)

    def load_image(self, path: Path) -> None:
        try:
            image = Image.open(path)
            image = ImageOps.exif_transpose(image).convert("RGB")
        except Exception as exc:
            messagebox.showerror("Open image failed", str(exc))
            return

        self.image_path = path
        self.image = image
        self.boxes = self.load_existing_boxes(path, image.size)
        self.drag_start = None
        self.drag_current = None
        self.selected_index = None
        self.update_image_counter()
        self.status_var.set(f"Opened {path.name} ({image.width}x{image.height}) from {self.folder_path}.")
        self.refresh_box_list()
        self.redraw()

    def load_existing_boxes(self, path: Path, image_size: tuple[int, int]) -> list[dict]:
        label_paths = [
            DATASET_DIR / "labels" / "unknown" / f"{path.stem}.txt",
            DATASET_DIR / "labels" / "train" / f"{path.stem}.txt",
            DATASET_DIR / "labels" / "test" / f"{path.stem}.txt",
            DATASET_DIR / "labels" / "val" / f"{path.stem}.txt",
        ]
        label_path = next((candidate for candidate in label_paths if candidate.exists()), None)
        if label_path is None:
            return []

        width, height = image_size
        boxes: list[dict] = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                class_id = int(float(parts[0]))
                x_center, y_center, box_width, box_height = (float(value) for value in parts[1:])
            except ValueError:
                continue
            x1 = (x_center - box_width / 2) * width
            y1 = (y_center - box_height / 2) * height
            x2 = (x_center + box_width / 2) * width
            y2 = (y_center + box_height / 2) * height
            boxes.append({"cls": class_id, "xyxy": self.normalized_xyxy(x1, y1, x2, y2)})
        return boxes

    def normalized_xyxy(self, x1: float, y1: float, x2: float, y2: float) -> list[float]:
        if self.image is None:
            return [0, 0, 0, 0]
        width, height = self.image.size
        left = clamp(min(x1, x2), 0, width)
        top = clamp(min(y1, y2), 0, height)
        right = clamp(max(x1, x2), 0, width)
        bottom = clamp(max(y1, y2), 0, height)
        return [left, top, right, bottom]

    def on_mouse_down(self, event: tk.Event) -> None:
        if self.image is None:
            return
        if self.selected_is_no_defect():
            self.status_var.set("OK: save to Training or Test without drawing boxes.")
            return
        point = self.canvas_to_image(event.x, event.y)
        if point is None:
            return
        self.drag_start = point
        self.drag_current = point
        self.redraw()

    def on_mouse_drag(self, event: tk.Event) -> None:
        if self.image is None or self.drag_start is None:
            return
        point = self.canvas_to_image(event.x, event.y, clamp_to_image=True)
        if point is None:
            return
        self.drag_current = point
        self.redraw()

    def on_mouse_up(self, event: tk.Event) -> None:
        if self.image is None or self.drag_start is None:
            return
        point = self.canvas_to_image(event.x, event.y, clamp_to_image=True)
        if point is None:
            self.drag_start = None
            self.drag_current = None
            self.redraw()
            return

        x1, y1 = self.drag_start
        x2, y2 = point
        box = self.normalized_xyxy(x1, y1, x2, y2)
        self.drag_start = None
        self.drag_current = None

        if abs(box[2] - box[0]) < 5 or abs(box[3] - box[1]) < 5:
            self.redraw()
            return

        self.boxes.append({"cls": self.selected_class_id(), "xyxy": box})
        self.selected_index = len(self.boxes) - 1
        self.refresh_box_list()
        self.redraw()

    def canvas_to_image(self, canvas_x: float, canvas_y: float, clamp_to_image: bool = False) -> tuple[float, float] | None:
        if self.image is None:
            return None
        offset_x, offset_y = self.image_offset
        image_x = (canvas_x - offset_x) / self.display_scale
        image_y = (canvas_y - offset_y) / self.display_scale
        width, height = self.image.size

        if clamp_to_image:
            return clamp(image_x, 0, width), clamp(image_y, 0, height)

        if image_x < 0 or image_y < 0 or image_x > width or image_y > height:
            return None
        return image_x, image_y

    def image_to_canvas(self, x: float, y: float) -> tuple[float, float]:
        offset_x, offset_y = self.image_offset
        return offset_x + x * self.display_scale, offset_y + y * self.display_scale

    def redraw(self) -> None:
        self.canvas.delete("all")
        if self.image is None:
            self.canvas.create_text(
                self.canvas.winfo_width() / 2,
                self.canvas.winfo_height() / 2,
                text="Open an image to start labeling",
                fill="#d4d4d4",
                font=("Segoe UI", 16),
            )
            return

        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        image_width, image_height = self.image.size
        scale = min(canvas_width / image_width, canvas_height / image_height, 1.0)
        self.display_scale = max(scale, 0.05)
        display_width = max(1, int(image_width * self.display_scale))
        display_height = max(1, int(image_height * self.display_scale))
        self.image_offset = ((canvas_width - display_width) // 2, (canvas_height - display_height) // 2)

        display_image = self.image.resize((display_width, display_height), Image.Resampling.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(display_image)
        self.canvas.create_image(*self.image_offset, anchor="nw", image=self.tk_image)

        for index, box in enumerate(self.boxes):
            self.draw_box(index, box, selected=index == self.selected_index)

        if self.drag_start and self.drag_current:
            x1, y1 = self.drag_start
            x2, y2 = self.drag_current
            self.draw_raw_box(x1, y1, x2, y2, "#22c55e", "draft")

    def draw_box(self, index: int, box: dict, selected: bool = False) -> None:
        x1, y1, x2, y2 = box["xyxy"]
        class_id = int(box["cls"])
        class_name = class_display_name(self.classes[class_id]) if 0 <= class_id < len(self.classes) else f"class_{class_id}"
        color = "#facc15" if selected else "#38bdf8"
        self.draw_raw_box(x1, y1, x2, y2, color, f"{index + 1}. {class_name}")

    def draw_raw_box(self, x1: float, y1: float, x2: float, y2: float, color: str, label: str) -> None:
        cx1, cy1 = self.image_to_canvas(x1, y1)
        cx2, cy2 = self.image_to_canvas(x2, y2)
        self.canvas.create_rectangle(cx1, cy1, cx2, cy2, outline=color, width=2)

        text_x = min(cx1, cx2) + 4
        text_y = max(min(cy1, cy2) - 16, 2)
        text_id = self.canvas.create_text(text_x, text_y, anchor="nw", text=label, fill="#ffffff", font=("Segoe UI", 9, "bold"))
        bbox = self.canvas.bbox(text_id)
        if bbox:
            pad = 3
            bg_id = self.canvas.create_rectangle(
                bbox[0] - pad,
                bbox[1] - pad,
                bbox[2] + pad,
                bbox[3] + pad,
                fill="#111827",
                outline=color,
            )
            self.canvas.tag_raise(text_id, bg_id)

    def refresh_box_list(self) -> None:
        self.box_list.delete(0, tk.END)
        for index, box in enumerate(self.boxes):
            x1, y1, x2, y2 = box["xyxy"]
            class_id = int(box["cls"])
            class_name = class_display_name(self.classes[class_id]) if 0 <= class_id < len(self.classes) else f"class_{class_id}"
            self.box_list.insert(tk.END, f"{index + 1}. {class_name} [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")
        if self.selected_index is not None and 0 <= self.selected_index < len(self.boxes):
            self.box_list.selection_set(self.selected_index)
            self.box_list.see(self.selected_index)

    def on_box_select(self, _event: tk.Event) -> None:
        selection = self.box_list.curselection()
        self.selected_index = int(selection[0]) if selection else None
        self.redraw()

    def undo_box(self) -> None:
        if not self.boxes:
            return
        self.boxes.pop()
        self.selected_index = None
        self.refresh_box_list()
        self.redraw()

    def delete_selected_box(self) -> None:
        if self.selected_index is None or not (0 <= self.selected_index < len(self.boxes)):
            return
        del self.boxes[self.selected_index]
        self.selected_index = None
        self.refresh_box_list()
        self.redraw()

    def clear_boxes(self) -> None:
        if not self.boxes:
            return
        if not messagebox.askyesno("Clear boxes", "Remove all boxes for this image?"):
            return
        self.boxes.clear()
        self.selected_index = None
        self.refresh_box_list()
        self.redraw()

    def set_selected_type(self) -> None:
        if self.selected_index is None or not (0 <= self.selected_index < len(self.boxes)):
            return
        if self.selected_is_no_defect():
            self.status_var.set("OK is for the whole image, not a box.")
            return
        self.boxes[self.selected_index]["cls"] = self.selected_class_id()
        self.refresh_box_list()
        self.redraw()

    def save_split(self, split: str) -> None:
        if self.image is None or self.image_path is None:
            messagebox.showwarning("No image", "Open an image first.")
            return
        no_defect = self.selected_is_no_defect()
        saved_boxes = self.clone_boxes()
        saved_class_var = self.class_var.get()
        if no_defect and self.boxes:
            should_save = messagebox.askyesno(
                "Save as OK",
                "Save this image as OK with an empty YOLO label file and ignore drawn boxes?",
            )
            if not should_save:
                return
        if not self.boxes:
            should_save = no_defect or messagebox.askyesno("No boxes", "Save this image with an empty YOLO label file?")
            if not should_save:
                return

        image_dir = DATASET_DIR / "images" / split
        label_dir = DATASET_DIR / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        suffix = self.image_path.suffix.lower()
        if suffix not in IMAGE_EXTENSIONS:
            suffix = ".jpg"
        destination_image = unique_path(image_dir / f"{self.image_path.stem}{suffix}")
        destination_label = label_dir / f"{destination_image.stem}.txt"
        source_image = self.image_path
        source_index = self.current_image_index
        folder_path = self.folder_path
        image_files = self.image_files.copy()

        try:
            self.save_image(destination_image)
            label_text = "" if no_defect else self.to_yolo_text()
            destination_label.write_text(label_text, encoding="utf-8")
            source_removed = self.remove_original_if_requested()
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return

        self.save_history.append({
            "source_image": source_image,
            "source_removed": source_removed,
            "source_index": source_index,
            "destination_image": destination_image,
            "destination_label": destination_label,
            "folder_path": folder_path,
            "image_files": image_files,
            "boxes": saved_boxes,
            "class_var": saved_class_var,
            "split": split,
        })
        if len(self.save_history) > MAX_BACK_STEPS:
            self.save_history = self.save_history[-MAX_BACK_STEPS:]

        label_status = "empty OK label" if no_defect else f"{len(self.boxes)} box(es)"
        back_status = f" Back history: {len(self.save_history)}/{MAX_BACK_STEPS}."
        saved_message = (
            f"Saved {label_status} to dataset/images/{split}/{destination_image.name} "
            f"and dataset/labels/{split}/{destination_label.name}.{back_status}"
        )
        if self.advance_after_save(source_image, source_removed):
            self.status_var.set(f"{saved_message} Next: {self.image_path.name}.")
        else:
            self.status_var.set(f"{saved_message} No more images after this one.")

    def save_image(self, destination: Path) -> None:
        if self.image is None:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix.lower() in {".jpg", ".jpeg"}:
            self.image.save(destination, quality=95)
        else:
            self.image.save(destination)

    def clone_boxes(self) -> list[dict]:
        return [{"cls": box["cls"], "xyxy": box["xyxy"].copy()} for box in self.boxes]

    def undo_last_save(self) -> None:
        if not self.save_history:
            self.status_var.set("Nothing to back.")
            return
        action = self.save_history[-1]

        source_image: Path = action["source_image"]
        destination_image: Path = action["destination_image"]
        destination_label: Path = action["destination_label"]
        source_removed: bool = action["source_removed"]

        if self.image_path != source_image and self.boxes:
            should_undo = messagebox.askyesno(
                "Back",
                "Undo the last save and return to the previous image? Unsaved boxes on the current image will be lost.",
            )
            if not should_undo:
                return

        try:
            if source_removed and not source_image.exists() and destination_image.exists():
                source_image.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(destination_image, source_image)
            destination_label.unlink(missing_ok=True)
            destination_image.unlink(missing_ok=True)
        except Exception as exc:
            messagebox.showerror("Back failed", str(exc))
            return

        self.folder_path = action["folder_path"]
        self.image_files = [
            path for path in action["image_files"] if path.exists() or path.resolve() == source_image.resolve()
        ]
        if source_image not in self.image_files and source_image.exists():
            self.image_files.insert(min(action["source_index"], len(self.image_files)), source_image)

        try:
            self.current_image_index = max(0, self.image_files.index(source_image))
        except ValueError:
            self.current_image_index = min(max(action["source_index"], 0), max(len(self.image_files) - 1, 0))

        if source_image.exists():
            self.load_image(source_image)
            self.boxes = self.clone_action_boxes(action)
            self.class_var.set(action["class_var"])
            self.refresh_box_list()
            self.redraw()
        else:
            self.update_image_counter()

        self.save_history.pop()
        self.status_var.set(
            f"Back: removed saved {action['split']} copy and returned to {source_image.name}. "
            f"Remaining back history: {len(self.save_history)}/{MAX_BACK_STEPS}."
        )

    def clone_action_boxes(self, action: dict) -> list[dict]:
        return [{"cls": box["cls"], "xyxy": box["xyxy"].copy()} for box in action["boxes"]]

    def remove_original_if_requested(self) -> bool:
        if not self.remove_unknown_var.get() or self.image_path is None:
            return False
        unknown_dir = (DATASET_DIR / "unknown").resolve()
        source = self.image_path.resolve()
        try:
            source.relative_to(unknown_dir)
        except ValueError:
            return False
        (DATASET_DIR / "labels" / "unknown" / f"{source.stem}.txt").unlink(missing_ok=True)
        source.unlink(missing_ok=True)
        return True

    def advance_after_save(self, source_image: Path, source_removed: bool) -> bool:
        if not self.image_files:
            return False

        if source_removed:
            removed_index = self.current_image_index
            self.image_files = [path for path in self.image_files if path.resolve() != source_image.resolve()]
            if not self.image_files:
                self.image_path = None
                self.image = None
                self.tk_image = None
                self.boxes.clear()
                self.selected_index = None
                self.current_image_index = -1
                self.update_image_counter()
                self.refresh_box_list()
                self.redraw()
                return False
            self.load_image_at(min(removed_index, len(self.image_files) - 1))
            return True

        next_index = self.current_image_index + 1
        if next_index >= len(self.image_files):
            return False
        self.load_image_at(next_index)
        return True

    def to_yolo_text(self) -> str:
        if self.image is None:
            return ""
        image_width, image_height = self.image.size
        lines = []
        for box in self.boxes:
            x1, y1, x2, y2 = box["xyxy"]
            box_width = max(x2 - x1, 0)
            box_height = max(y2 - y1, 0)
            x_center = x1 + box_width / 2
            y_center = y1 + box_height / 2
            lines.append(
                f"{int(box['cls'])} "
                f"{x_center / image_width:.6f} "
                f"{y_center / image_height:.6f} "
                f"{box_width / image_width:.6f} "
                f"{box_height / image_height:.6f}"
            )
        return "\n".join(lines) + ("\n" if lines else "")


def main() -> None:
    app = LabelTool()
    app.mainloop()


if __name__ == "__main__":
    main()
