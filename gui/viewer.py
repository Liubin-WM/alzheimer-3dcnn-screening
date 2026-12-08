"""Display a seeded synthetic volume and its Grad-CAM overlay."""
import argparse
from pathlib import Path
import sys

import torch

from models.volume_cnn import VolumeCNN
from vis.grad_cam import grad_cam


def synthetic_example(seed: int = 21) -> tuple[torch.Tensor, torch.Tensor, int]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = VolumeCNN().eval()
    volume = torch.randn(1, 1, 24, 32, 32, generator=torch.Generator().manual_seed(seed + 1))
    logits, heat = grad_cam(model, model.target, volume)
    return volume[0, 0], heat[0], int(logits.argmax(1)[0])


def draw_slice(figure, volume: torch.Tensor, heat: torch.Tensor, depth: int, output: int) -> None:
    figure.clear()
    left, right = figure.subplots(1, 2)
    for panel in (left, right):
        panel.imshow(volume[depth], cmap="gray", vmin=-2.5, vmax=2.5)
        panel.set_axis_off()
    left.set_title(f"Synthetic slice {depth}")
    right.imshow(heat[depth], cmap="magma", vmin=0, vmax=1, alpha=0.60)
    right.set_title(f"Grad-CAM for output {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--output", type=Path, help="save one image without launching the viewer")
    args = parser.parse_args()
    torch.set_num_threads(1)
    from matplotlib.figure import Figure

    volume, heat, output = synthetic_example(args.seed)
    figure = Figure(figsize=(8, 4), layout="constrained")
    depth = len(volume) // 2
    draw_slice(figure, volume, heat, depth, output)
    if args.output:
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        FigureCanvasAgg(figure)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.output, dpi=160, metadata={"Software": None})
        return 0

    import PyQt5
    from PyQt5.QtCore import QCoreApplication, Qt
    from PyQt5.QtWidgets import QApplication, QLabel, QSlider, QVBoxLayout, QWidget
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

    # Windows virtual environments can resolve the base Python executable first.
    wheel_plugins = Path(PyQt5.__file__).resolve().parent / "Qt5" / "plugins"
    if wheel_plugins.is_dir():
        QCoreApplication.addLibraryPath(str(wheel_plugins))
    app = QApplication(sys.argv[:1])
    canvas = FigureCanvasQTAgg(figure)
    window = QWidget()
    window.setWindowTitle("Synthetic 3D CNN viewer")
    layout = QVBoxLayout(window)
    layout.addWidget(QLabel("Synthetic volume with randomly initialized model weights"))
    layout.addWidget(canvas)
    slider = QSlider(Qt.Horizontal)
    slider.setRange(0, len(volume) - 1)
    slider.setValue(depth)

    def update(value: int) -> None:
        draw_slice(figure, volume, heat, value, output)
        canvas.draw_idle()

    slider.valueChanged.connect(update)
    layout.addWidget(slider)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
