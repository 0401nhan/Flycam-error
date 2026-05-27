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


def ensure_dataset_dirs() -> None:
    for split in ("train", "test"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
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
    return ["error"]


def load_classes() -> list[str]:
    data = load_data_yaml()
    classes = normalize_names(data.get("names"))
    return classes or ["error"]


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

        self.class_var = tk.StringVar()
        self.new_class_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Open an image, draw a box, choose error type, then save to Training or Test.")
        self.remove_unknown_var = tk.BooleanVar(value=False)

        self._build_ui()
        self._refresh_class_combo()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(self, padding=(10, 8))
        toolbar.grid(row=0, column=0, sticky="ew")
        toolbar.columnconfigure(8, weight=1)

        ttk.Button(toolbar, text="Open Image", command=self.open_image).grid(row=0, column=0, padx=(0, 8))
        ttk.Label(toolbar, text="Error type").grid(row=0, column=1, padx=(0, 6))
        self.class_combo = ttk.Combobox(toolbar, textvariable=self.class_var, state="readonly", width=24)
        self.class_combo.grid(row=0, column=2, padx=(0, 8))

        ttk.Entry(toolbar, textvariable=self.new_class_var, width=22).grid(row=0, column=3, padx=(0, 6))
        ttk.Button(toolbar, text="Add Type", command=self.add_class).grid(row=0, column=4, padx=(0, 12))
        ttk.Button(toolbar, text="Undo Box", command=self.undo_box).grid(row=0, column=5, padx=(0, 6))
        ttk.Button(toolbar, text="Delete Selected", command=self.delete_selected_box).grid(row=0, column=6, padx=(0, 6))
        ttk.Button(toolbar, text="Clear Boxes", command=self.clear_boxes).grid(row=0, column=7, padx=(0, 6))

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
        ttk.Button(save_frame, text="Training", command=lambda: self.save_split("train")).grid(row=0, column=0, sticky="ew", padx=(0, 5))
        ttk.Button(save_frame, text="Test", command=lambda: self.save_split("test")).grid(row=0, column=1, sticky="ew", padx=(5, 0))

        ttk.Label(
            panel,
            text="Drag on the image to mark a defect. Labels are saved in YOLO format.",
            wraplength=270,
            foreground="#555555",
        ).grid(row=5, column=0, sticky="ew", pady=(16, 0))

        status = ttk.Label(self, textvariable=self.status_var, anchor="w", padding=(10, 6))
        status.grid(row=2, column=0, sticky="ew")

    def _refresh_class_combo(self) -> None:
        values = [f"{index}: {name}" for index, name in enumerate(self.classes)]
        self.class_combo["values"] = values
        if values and self.class_var.get() not in values:
            self.class_var.set(values[0])

    def selected_class_id(self) -> int:
        value = self.class_var.get()
        try:
            return int(value.split(":", 1)[0])
        except (ValueError, IndexError):
            return 0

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
        self.load_image(Path(file_path))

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
        self.status_var.set(f"Opened {path.name} ({image.width}x{image.height}).")
        self.refresh_box_list()
        self.redraw()

    def load_existing_boxes(self, path: Path, image_size: tuple[int, int]) -> list[dict]:
        label_paths = [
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
        class_name = self.classes[class_id] if 0 <= class_id < len(self.classes) else f"class_{class_id}"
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
            class_name = self.classes[class_id] if 0 <= class_id < len(self.classes) else f"class_{class_id}"
            self.box_list.insert(tk.END, f"{index + 1}. {class_name} [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")
        if self.selected_index is not None and 0 <= self.selected_index < len(self.boxes):
            self.box_list.selection_set(self.selected_index)
            self.box_list.see(self.selected_index)

    def on_box_select(self, _event: tk.Event) -> None:
        selection = self.box_list.curselection()
        self.selected_index = int(selection[0]) if selection else None
        self.redraw()

    def add_class(self) -> None:
        name = self.new_class_var.get().strip()
        if not name:
            return
        if name in self.classes:
            self.status_var.set(f"Type already exists: {name}")
            return
        self.classes.append(name)
        write_data_yaml(self.classes)
        self.new_class_var.set("")
        self._refresh_class_combo()
        self.class_var.set(f"{len(self.classes) - 1}: {name}")
        self.refresh_box_list()
        self.redraw()
        self.status_var.set(f"Added error type: {name}")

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
        self.boxes[self.selected_index]["cls"] = self.selected_class_id()
        self.refresh_box_list()
        self.redraw()

    def save_split(self, split: str) -> None:
        if self.image is None or self.image_path is None:
            messagebox.showwarning("No image", "Open an image first.")
            return
        if not self.boxes:
            should_save = messagebox.askyesno("No boxes", "Save this image with an empty YOLO label file?")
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

        try:
            self.save_image(destination_image)
            destination_label.write_text(self.to_yolo_text(), encoding="utf-8")
            self.remove_original_if_requested()
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return

        self.status_var.set(
            f"Saved {len(self.boxes)} box(es) to dataset/images/{split}/{destination_image.name} "
            f"and dataset/labels/{split}/{destination_label.name}."
        )

    def save_image(self, destination: Path) -> None:
        if self.image is None:
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix.lower() in {".jpg", ".jpeg"}:
            self.image.save(destination, quality=95)
        else:
            self.image.save(destination)

    def remove_original_if_requested(self) -> None:
        if not self.remove_unknown_var.get() or self.image_path is None:
            return
        unknown_dir = (DATASET_DIR / "unknown").resolve()
        source = self.image_path.resolve()
        try:
            source.relative_to(unknown_dir)
        except ValueError:
            return
        source.unlink(missing_ok=True)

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
