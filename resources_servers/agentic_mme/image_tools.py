# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Independent implementation of Agentic-MME's public atomic image interface."""

import base64
import binascii
import math
from io import BytesIO
from typing import Annotated, Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from pydantic import BaseModel, ConfigDict, Field


class ImageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    image_index: int = Field(ge=0)
    label: str = Field(default="", max_length=1000)


class CropArgs(ImageArgs):
    bbox_2d: list[Annotated[float, Field(ge=0, le=1000)]] = Field(min_length=4, max_length=4)
    zoom_scale: float = Field(default=1.0, gt=0, le=16)


class RotateArgs(ImageArgs):
    angle: float = Field(ge=-360, le=360)
    expand: bool = True


class FlipArgs(ImageArgs):
    direction: Literal["horizontal", "vertical", "both"] = "horizontal"


class ResizeArgs(ImageArgs):
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    scale: float | None = Field(default=None, gt=0, le=16)


class EnhanceArgs(ImageArgs):
    brightness: float | None = Field(default=None, ge=0, le=100)
    contrast: float | None = Field(default=None, ge=0, le=100)
    sharpness: float | None = Field(default=None, ge=0, le=100)


class AutocontrastArgs(ImageArgs):
    cutoff: float = Field(default=0, ge=0, lt=50)


class BlurArgs(ImageArgs):
    radius: int = Field(default=2, ge=0, le=100)


class DenoiseArgs(ImageArgs):
    strength: int = Field(default=10, ge=0, le=100)


class EdgeArgs(ImageArgs):
    method: Literal["canny", "sobel", "simple"] = "canny"


class ThresholdArgs(ImageArgs):
    value: int = Field(default=128, ge=0, le=255)
    mode: Literal["binary", "binary_inv", "trunc", "tozero"] = "binary"


IMAGE_TOOLS: dict[str, tuple[type[ImageArgs], str]] = {
    "crop": (CropArgs, "Crop bbox_2d=[x1,y1,x2,y2] in 0–1000 coordinates; optionally zoom."),
    "rotate": (RotateArgs, "Rotate counterclockwise by angle degrees; optionally expand the canvas."),
    "flip": (FlipArgs, "Mirror horizontally, vertically, or both."),
    "resize": (ResizeArgs, "Resize using width and height, or a scale multiplier."),
    "enhance": (EnhanceArgs, "Adjust brightness, contrast, and sharpness; 1 means unchanged."),
    "grayscale": (ImageArgs, "Convert to grayscale."),
    "autocontrast": (AutocontrastArgs, "Stretch contrast, ignoring cutoff percent at each end."),
    "blur": (BlurArgs, "Apply Gaussian blur."),
    "sharpen": (ImageArgs, "Apply the sharpening filter."),
    "denoise": (DenoiseArgs, "Apply OpenCV non-local means color denoising."),
    "edge_detect": (EdgeArgs, "Find edges using canny, sobel, or the simple Pillow filter."),
    "invert": (ImageArgs, "Invert RGB colors."),
    "equalize": (ImageArgs, "Equalize the image histogram."),
    "threshold": (ThresholdArgs, "Threshold grayscale pixels using value and mode."),
}


def function_schema(name: str, model: type[BaseModel], description: str) -> dict[str, Any]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": model.model_json_schema(),
        "strict": False,
    }


def image_data_url(image: Image.Image) -> str:
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


# Same cap as the input images (benchmarks/agentic_mme/prepare.py and the reference harness).
MAX_MODEL_IMAGE_PIXELS = 2048 * 2048


def model_image_url(image: Image.Image) -> str:
    """Encode a tool result for the model: at most 2048x2048 pixels, as the smaller of PNG and JPEG
    (quality 95). Hosted endpoints reject requests over a byte limit, and every call resends every
    image. Each image is encoded once and the same bytes are resent, so the request prefix never
    changes; the workspace keeps the lossless image for later operations."""
    if image.width * image.height > MAX_MODEL_IMAGE_PIXELS:
        scale = math.sqrt(MAX_MODEL_IMAGE_PIXELS / (image.width * image.height))
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    png, jpeg = BytesIO(), BytesIO()
    image.save(png, format="PNG")
    image.convert("RGB").save(jpeg, format="JPEG", quality=95)
    mime, stream = ("jpeg", jpeg) if jpeg.tell() < png.tell() else ("png", png)
    return f"data:image/{mime};base64," + base64.b64encode(stream.getvalue()).decode("ascii")


# A safety cap on an input image's encoded size, checked on the base64 text before it is decoded, so a payload's
# memory stays bounded. It grows with the pixel limit: 4 bytes per pixel (8-bit RGBA) plus 1 MiB for headers,
# metadata and PNG's per-row filter bytes. That covers an 8-bit PNG, but it is not a bound on every encoding: a
# JPEG saved at quality 100 without chroma subsampling can take a little more than 4 bytes per pixel. The cap is
# therefore never below the former fixed allowance of 48,000,000 bytes (64,000,000 base64 characters), so an input
# accepted before is still accepted at a small pixel limit.
_MAX_BYTES_PER_PIXEL = 4
_ENCODING_OVERHEAD_BYTES = 1 << 20
_MIN_INPUT_BYTES = 48_000_000
# Pillow's default decompression-bomb limit (PIL.Image.MAX_IMAGE_PIXELS), the downscaling source ceiling when a
# process has disabled Pillow's own limit.
_PILLOW_DEFAULT_MAX_IMAGE_PIXELS = 1024 * 1024 * 1024 // 4 // 3


class InputImageError(ValueError):
    """An input image of the task is not one the workspace accepts: not a supported data URL, not decodable,
    or larger than the configured limits.

    It describes the task, not the server, so retrying the same task fails the same way."""


def fit_to_pixels(image: Image.Image, max_pixels: int) -> Image.Image:
    """Scale ``image`` down, keeping its aspect ratio, to at most ``max_pixels`` pixels."""
    scale = math.sqrt(max_pixels / (image.width * image.height))
    width, height = max(1, int(image.width * scale)), max(1, int(image.height * scale))
    # Clamping a side up to 1 pixel (a very elongated image) can push the product over the budget: shrink the
    # longer side so it stays within max_pixels.
    if width * height > max_pixels:
        if width >= height:
            width = max(1, max_pixels // height)
        else:
            height = max(1, max_pixels // width)
    size = (width, height)
    # JPEG decodes directly at a reduced scale (a power of two at least as large as size).
    image.draft("RGB", size)
    return image.convert("RGB").resize(size, Image.Resampling.LANCZOS)


class ImageWorkspace:
    """Per-episode image indices; no model-controlled filesystem or URL access."""

    def __init__(
        self,
        *,
        max_pixels: int = 16_000_000,
        max_total_pixels: int = 64_000_000,
        max_images: int | None = None,
        downscale_inputs: bool = False,
    ) -> None:
        self.images: list[Image.Image] = []
        self.max_pixels = max_pixels
        self.max_total_pixels = max_total_pixels
        # Every image goes into every later model request, so this caps the images per request.
        self.max_images = max_images
        # Input images over max_pixels: False rejects them, True scales them down to max_pixels.
        self.downscale_inputs = downscale_inputs
        self.downscaled_inputs: list[tuple[tuple[int, int], tuple[int, int]]] = []
        self.total_pixels = 0

    @property
    def max_input_pixels(self) -> int:
        """The largest input image ``load`` decodes: max_pixels, or with downscaling Pillow's own
        decompression-bomb limit, since a larger input is scaled down rather than refused. A process that
        disables Pillow's limit (Image.MAX_IMAGE_PIXELS = None) still gets Pillow's default here."""
        if self.downscale_inputs:
            return max(self.max_pixels, int(Image.MAX_IMAGE_PIXELS or _PILLOW_DEFAULT_MAX_IMAGE_PIXELS))
        return self.max_pixels

    @property
    def max_input_bytes(self) -> int:
        """The encoded-size safety cap for an input image (see _MIN_INPUT_BYTES)."""
        return max(_MIN_INPUT_BYTES, self.max_input_pixels * _MAX_BYTES_PER_PIXEL + _ENCODING_OVERHEAD_BYTES)

    def check_size(self, width: int, height: int) -> None:
        if self.max_images is not None and len(self.images) >= self.max_images:
            raise ValueError(
                f"image limit reached: a model request holds at most {self.max_images} images; "
                "answer with the images you have"
            )
        pixels = width * height
        if min(width, height) < 1 or pixels > self.max_pixels:
            raise ValueError("image dimensions exceed the configured per-image limit")
        if pixels + self.total_pixels > self.max_total_pixels:
            raise ValueError("image workspace pixel budget exhausted")

    def add(self, image: Image.Image) -> int:
        self.check_size(*image.size)
        self.images.append(image.convert("RGB"))
        self.total_pixels += image.width * image.height
        return len(self.images) - 1

    def load(self, data_url: str) -> int:
        """Add an input image of the task, given as a base64 data URL. Raises InputImageError if it is refused."""
        prefix, separator, encoded = data_url.partition(",")
        if not separator or prefix not in {
            "data:image/png;base64",
            "data:image/jpeg;base64",
            "data:image/webp;base64",
        }:
            raise InputImageError("input images must be PNG/JPEG/WebP base64 data URLs; convert the dataset first")
        size = len(encoded) * 3 // 4
        if size > self.max_input_bytes:
            raise InputImageError(
                f"input image is {size / 1e6:.1f} MB encoded, over the {self.max_input_bytes / 1e6:.1f} MB cap "
                f"for images of at most {self.max_input_pixels:,} pixels; raise max_image_pixels or shrink the image"
            )
        try:
            data = base64.b64decode(encoded, validate=True)
        except binascii.Error as error:
            raise InputImageError(f"input image is not valid base64: {error}") from error
        try:
            with Image.open(BytesIO(data)) as image:
                original = image.size
                # Image.open reads only the header: refuse a source over the decode ceiling before any raster
                # is decoded (Pillow itself only warns up to twice Image.MAX_IMAGE_PIXELS).
                if image.width * image.height > self.max_input_pixels:
                    raise InputImageError(
                        f"input image {original[0]}x{original[1]}: image dimensions exceed the "
                        f"{self.max_input_pixels:,}-pixel input limit"
                    )
                if self.downscale_inputs and image.width * image.height > self.max_pixels:
                    image = fit_to_pixels(image, self.max_pixels)
                    self.downscaled_inputs.append((original, image.size))
                try:
                    return self.add(image)
                except ValueError as error:
                    raise InputImageError(f"input image {original[0]}x{original[1]}: {error}") from error
        except (OSError, Image.DecompressionBombError) as error:
            raise InputImageError(f"input image cannot be decoded: {error}") from error

    def get(self, index: int) -> Image.Image:
        if not 0 <= index < len(self.images):
            raise ValueError("image_index does not exist in this rollout")
        return self.images[index]

    def apply(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in IMAGE_TOOLS:
            raise ValueError("unknown image tool")
        args = IMAGE_TOOLS[name][0].model_validate(arguments)
        image = self.get(args.image_index)
        if name not in {"crop", "resize", "rotate"}:
            self.check_size(*image.size)
        if isinstance(args, CropArgs):
            x1, y1, x2, y2 = args.bbox_2d
            box = (
                int(min(x1, x2) * image.width / 1000),
                int(min(y1, y2) * image.height / 1000),
                int(max(x1, x2) * image.width / 1000),
                int(max(y1, y2) * image.height / 1000),
            )
            zoom = max(1.0, args.zoom_scale)
            size = (int((box[2] - box[0]) * zoom), int((box[3] - box[1]) * zoom))
            self.check_size(*size)
            out = image.crop(box)
            if zoom > 1:
                out = out.resize(size, Image.Resampling.LANCZOS)
        elif isinstance(args, RotateArgs):
            angle = math.radians(args.angle)
            width, height = image.size
            # Pillow turns right angles by transpose, which keeps the pixel count; bound only other angles.
            if args.expand and args.angle % 90:
                # Conservative bound before Pillow allocates the expanded canvas.
                width = math.ceil(abs(image.width * math.cos(angle)) + abs(image.height * math.sin(angle))) + 2
                height = math.ceil(abs(image.width * math.sin(angle)) + abs(image.height * math.cos(angle))) + 2
            self.check_size(width, height)
            out = image.rotate(args.angle, expand=args.expand)
        elif isinstance(args, FlipArgs):
            out = ImageOps.mirror(image) if args.direction in {"horizontal", "both"} else image
            if args.direction in {"vertical", "both"}:
                out = ImageOps.flip(out)
        elif isinstance(args, ResizeArgs):
            if args.width is not None and args.height is not None:
                size = (args.width, args.height)
            elif args.scale is not None:
                size = (int(image.width * args.scale), int(image.height * args.scale))
            else:
                raise ValueError("resize needs width and height, or scale")
            self.check_size(*size)
            out = image.resize(size, Image.Resampling.LANCZOS)
        elif isinstance(args, EnhanceArgs):
            out = image
            for enhancer, value in (
                (ImageEnhance.Brightness, args.brightness),
                (ImageEnhance.Contrast, args.contrast),
                (ImageEnhance.Sharpness, args.sharpness),
            ):
                if value is not None:
                    out = enhancer(out).enhance(value)
        elif isinstance(args, AutocontrastArgs):
            out = ImageOps.autocontrast(image, cutoff=args.cutoff)
        elif isinstance(args, BlurArgs):
            out = image.filter(ImageFilter.GaussianBlur(args.radius))
        elif isinstance(args, DenoiseArgs):
            out = Image.fromarray(
                cv2.fastNlMeansDenoisingColored(np.asarray(image), None, args.strength, args.strength, 7, 21)
            )
        elif isinstance(args, EdgeArgs):
            gray = np.asarray(image.convert("L"))
            if args.method == "canny":
                out = Image.fromarray(cv2.Canny(gray, 100, 200))
            elif args.method == "sobel":
                x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
                y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
                out = Image.fromarray(np.clip(np.hypot(x, y), 0, 255).astype(np.uint8))
            else:
                out = image.filter(ImageFilter.FIND_EDGES)
        elif isinstance(args, ThresholdArgs):
            values = np.asarray(image.convert("L"))
            above = values > args.value
            if args.mode == "binary":
                values = np.where(above, 255, 0)
            elif args.mode == "binary_inv":
                values = np.where(above, 0, 255)
            elif args.mode == "trunc":
                values = np.minimum(values, args.value)
            else:
                values = np.where(above, values, 0)
            out = Image.fromarray(values.astype(np.uint8))
        elif name == "grayscale":
            out = ImageOps.grayscale(image)
        elif name == "sharpen":
            out = image.filter(ImageFilter.SHARPEN)
        elif name == "invert":
            out = ImageOps.invert(image)
        else:
            out = ImageOps.equalize(image)
        index = self.add(out)
        return {
            "ok": True,
            "op": name,
            "source_image_index": args.image_index,
            "new_image_index": index,
            "label": args.label,
            "size": list(out.size),
            "image_url": model_image_url(self.images[index]),
        }
