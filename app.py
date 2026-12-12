import tkinter as tk
import numpy as np
import pandas as pd
from network import Network


def load_training_data():
    train_data = pd.read_csv("mnist.csv")
    train_labels = train_data.iloc[:, 0].to_numpy()

    train_images = train_data.iloc[:, 1:].to_numpy()
    train_images = train_images.astype('float32') / 255

    return (train_images, train_labels)


CELL = 10
SIZE = 28

network = Network([784, 128, 64, 10])
grid = np.zeros((SIZE, SIZE))

root = tk.Tk()
root.title("MNIST")

# --- top row: settings + train button ---
top = tk.Frame(root)
top.pack()

tk.Label(top, text="epochs").pack(side=tk.LEFT)
epochs_entry = tk.Entry(top, width=5)
epochs_entry.insert(0, "5")
epochs_entry.pack(side=tk.LEFT)

tk.Label(top, text="eta").pack(side=tk.LEFT)
eta_entry = tk.Entry(top, width=6)
eta_entry.insert(0, "0.1")
eta_entry.pack(side=tk.LEFT)

tk.Label(top, text="batch").pack(side=tk.LEFT)
batch_entry = tk.Entry(top, width=5)
batch_entry.insert(0, "20")
batch_entry.pack(side=tk.LEFT)

status = tk.Label(root, text="untrained")


def train():
    status.config(text="training...")
    root.update()
    images, labels = load_training_data()
    network.run_gradient(images, labels,
                        int(batch_entry.get()),
                        float(eta_entry.get()),
                        int(epochs_entry.get()))
    status.config(text="trained")


tk.Button(top, text="train", command=train).pack(side=tk.LEFT)
status.pack()


canvas = tk.Canvas(root, width=SIZE * CELL, height=SIZE * CELL, bg="black")
canvas.pack()


def color_cell(r, c):
    v = int(grid[r, c])
    color = f"#{v:02x}{v:02x}{v:02x}"
    canvas.create_rectangle(c * CELL, r * CELL, (c + 1) * CELL, (r + 1) * CELL,
                            fill=color, outline="")

def paint(event): 
    r, c = event.y // CELL, event.x // CELL
    # full white in the center gray on the 4 neighbors like MNIST
    for dr, dc, amount in [(0, 0, 255), (1, 0, 100), (-1, 0, 100), (0, 1, 100), (0, -1, 100)]:
        rr, cc = r + dr, c + dc
        if 0 <= rr < SIZE and 0 <= cc < SIZE:
            grid[rr, cc] = min(255, grid[rr, cc] + amount)
            color_cell(rr, cc)


canvas.bind("<B1-Motion>", paint)
canvas.bind("<Button-1>", paint)


bottom = tk.Frame(root)
bottom.pack()
result = tk.Label(root, text="prediction: -")


def predict():
    pixels = grid.flatten().tolist()
    x = np.array(pixels).reshape(1, 784) / 255 # feed_through expects batch x 784
    probs = network.predict(x)[:, 0]
    result.config(text=f"prediction: {np.argmax(probs)}  ({probs.max():.2f})")


def clear():
    grid[:] = 0
    canvas.delete("all")
    result.config(text="prediction: -")


tk.Button(bottom, text="predict", command=predict).pack(side=tk.LEFT)
tk.Button(bottom, text="clear", command=clear).pack(side=tk.LEFT)
result.pack()

root.mainloop()
