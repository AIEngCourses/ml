"""Versi Gradio (untuk dijalankan lokal)."""
import gradio as gr

from inference import predict


def run(img):
    if img is None:
        raise gr.Error("Upload gambar dulu.")
    return predict(img)


demo = gr.Interface(
    fn=run,
    inputs=gr.Image(type="pil", image_mode=None, label="Gambar pakaian"),
    outputs=[
        gr.Label(num_top_classes=3, label="Prediksi"),
        gr.Image(label="Input model (28x28)"),
    ],
    title="Klasifikasi Fashion-MNIST",
)

if __name__ == "__main__":
    demo.launch()
