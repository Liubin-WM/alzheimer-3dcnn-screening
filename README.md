# Volumetric CNN and Grad-CAM demo

An educational 3D CNN with channel and spatial attention, class-conditioned Grad-CAM, and a desktop viewer for synthetic tensors.

![Random synthetic volume slice next to its model activation overlay](assets/synthetic_grad_cam.png)

~~~mermaid
flowchart LR
    V[Generated 3D tensor] --> C[3D convolution blocks]
    C --> A[Channel and spatial attention]
    A --> L[Class logits]
    C --> G[3D Grad-CAM]
    L --> G
    V --> U[Slice viewer]
    G --> U
~~~

## Quickstart

Use Python 3.10–3.13. The PyQt5 viewer runs on a desktop. The output option saves a PNG using the headless Matplotlib backend.

~~~bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m gui.viewer --output output/synthetic_grad_cam.png
python -m gui.viewer
python -m pytest -v
~~~

The viewer uses randomly initialized weights and generated noise tensors. Its output class index and heatmap illustrate the inference and visualization pipeline. They have no clinical interpretation.

| Directory | Purpose |
| --- | --- |
| [models](models) | 3D convolution, channel gating, spatial gating and a pooled classification head. |
| [vis](vis) | Gradients of the selected class logit with respect to a 3D layer, upsampled to the input grid. |
| [gui](gui) | Interactive depth slider and headless slice export. |
| [tests](tests) | Variable input shapes, Grad-CAM normalization, hook cleanup, zero-gradient behavior and seeded reproducibility. |

**4 tests passed** on Windows with Python 3.12 and PyTorch 2.7.1 CPU. This project is an independent 3D educational implementation inspired by undergraduate imaging work whose code appendix used a 2D model. [Grad-CAM method](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
