import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageTk


def recolor(
    image: np.ndarray,
    x: int,
    y: int,
    target: tuple[int, int, int],
    tolerance: int = 25,
) -> np.ndarray:
    if np.array_equal(image[y, x, :3], target):
        return image.copy()

    source = image[y, x, :3].astype(np.float32) / 255
    source_hsv = cv2.cvtColor(source.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)
    source_hue = source_hsv[0, 0, 0]
    source_chroma = source.max() - source.min()
    source_light = (source.max() + source.min()) / 2
    target_rgb = np.array(target, dtype=np.float32) / 255

    if target == (0, 0, 0):
        target_rgb[:] = 0.18 * source_light
    elif target == (255, 255, 255):
        target_rgb[:] = 1 - 0.18 * (1 - source_light)

    result = image.copy()
    chroma_limit = 0.08 * tolerance / 25

    step = max(1, 500_000 // image.shape[1])
    for top in range(0, image.shape[0], step):
        block = image[top : top + step]
        rgb = block[..., :3].astype(np.float32) / 255
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue, saturation, value = hsv.transpose(2, 0, 1)
        chroma = saturation * value
        if source_chroma <= 0.04:
            distance = np.maximum(chroma - source_chroma, 0)
            weight = np.clip(1 - distance / chroma_limit, 0, 1)
        else:
            hue_diff = np.abs(hue - source_hue)
            hue_diff = np.minimum(hue_diff, 360 - hue_diff)
            weight = np.clip((tolerance - hue_diff) / (tolerance * 0.36), 0, 1)

            weight *= np.clip(chroma / min(source_chroma, 0.08), 0, 1)
        mask = (weight > 0) & (block[..., 3] > 0)
        if not np.any(mask):
            continue

        pixels = rgb[mask]
        light = (pixels.max(axis=1) + pixels.min(axis=1)) / 2
        delta = (light - source_light)[:, None]
        shadows = np.minimum(delta, 0) / max(source_light, 1e-6)
        highlights = np.maximum(delta, 0) / max(1 - source_light, 1e-6)
        recolored = target_rgb * (1 + shadows) + (1 - target_rgb) * highlights
        blended = pixels + weight[mask, None] * (recolored - pixels)
        output = result[top : top + step]
        scaled = np.clip(blended, 0, 1) * 255
        output[mask, :3] = np.rint(scaled).astype(np.uint8)
    return result


def main() -> None:
    root = tk.Tk()
    root.title("Замена тона")
    original = result = None
    rows = columns = None
    selected = target = None
    tolerance = tk.IntVar(value=25)

    ttk.Label(root, text="Оригинал: выберите цвет левой кнопкой мыши").grid(
        row=2, column=0
    )
    ttk.Label(root, text="Результат").grid(row=2, column=1)
    before = tk.Label(root, borderwidth=0, highlightthickness=0)
    after = tk.Label(root, borderwidth=0, highlightthickness=0)
    before.grid(row=3, column=0, padx=6, pady=6)
    after.grid(row=3, column=1, padx=6, pady=6)

    def show(label: tk.Label, image: np.ndarray) -> None:
        preview = Image.fromarray(image[rows[:, None], columns])
        label.photo = ImageTk.PhotoImage(preview, master=root)
        label.configure(image=label.photo)

    def open_image() -> None:
        nonlocal original, result, rows, columns, selected, target
        filename = filedialog.askopenfilename(parent=root)
        if not filename:
            return
        try:
            with Image.open(Path(filename)) as image:
                rgba = ImageOps.exif_transpose(image).convert("RGBA")
                original = np.asarray(rgba)
        except (
            OSError,
            ValueError,
            MemoryError,
            Image.DecompressionBombError,
        ) as error:
            messagebox.showerror(
                "Не удалось открыть изображение", str(error), parent=root
            )
            return

        height, width = original.shape[:2]
        scale = min(
            1,
            (root.winfo_screenwidth() - 32) / (2 * width),
            (root.winfo_screenheight() - 160) / height,
        )
        preview_width = max(1, round(width * scale))
        preview_height = max(1, round(height * scale))

        preview_columns = np.arange(preview_width)
        preview_rows = np.arange(preview_height)
        columns = (2 * preview_columns + 1) * width // (2 * preview_width)
        rows = (2 * preview_rows + 1) * height // (2 * preview_height)
        result = None
        selected = target = None
        save_button.configure(state="disabled")
        show(before, original)
        show(after, original)

    def pick_color(event: tk.Event) -> None:
        nonlocal selected, target
        if original is None or not (
            0 <= event.x < len(columns) and 0 <= event.y < len(rows)
        ):
            return
        x, y = columns[event.x], rows[event.y]
        if original[y, x, 3] == 0:
            return
        source = tuple(map(int, original[y, x, :3]))
        color, _ = colorchooser.askcolor(
            color=source,
            title="Новый цвет",
            parent=root,
        )
        if color is None:
            return
        selected = (x, y)
        target = tuple(round(channel) for channel in color)
        apply_change()

    def apply_change(_value: str | None = None) -> None:
        nonlocal result
        if original is None or selected is None or target is None:
            return
        x, y = selected
        try:
            updated = recolor(original, x, y, target, tolerance.get())
            show(after, updated)
        except (cv2.error, MemoryError) as error:
            messagebox.showerror(
                "Не удалось заменить тон",
                str(error),
                parent=root,
            )
            return
        result = updated
        save_button.configure(state="normal")

    def save_image() -> None:
        filename = filedialog.asksaveasfilename(
            parent=root,
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
        )
        if filename:
            try:
                Image.fromarray(result).save(Path(filename), format="PNG")
            except OSError as error:
                messagebox.showerror(
                    "Не удалось сохранить PNG", str(error), parent=root
                )

    open_button = ttk.Button(root, text="Открыть…", command=open_image)
    open_button.grid(row=0, column=0, pady=6)
    save_button = ttk.Button(
        root, text="Сохранить PNG…", command=save_image, state="disabled"
    )
    save_button.grid(row=0, column=1, pady=6)
    tk.Scale(
        root,
        from_=1,
        to=60,
        orient="horizontal",
        length=180,
        label="Допуск тона",
        variable=tolerance,
        command=apply_change,
    ).grid(row=1, column=0, columnspan=2, pady=2)
    before.bind("<Button-1>", pick_color)
    root.mainloop()


if __name__ == "__main__":
    main()
