# Project: Neural Network With Attention
# Author: Lucia Šírová (xsirov01)
# File: start_menu.py

import tkinter as tk
from .training_ui import TrainingUI
from .model_loader_ui import ModelLoaderUI

class StartMenu:
    def __init__(self, root):
        """Constructs all start menu UI components."""
        self.root = root
        self.root.title("Movie Transformer")
        self.root.geometry("650x250")

        tk.Label(root, text="SFC Project", font=("Arial", 25)).pack(pady=15)
        tk.Label(root, text="Choose an action:", font=("Arial", 19)).pack(pady=5)

        tk.Button(root, text="Train a New Model", width=25, font=("Arial", 16), command=self.open_train_window).pack(pady=10)

        tk.Button(root, text="Load Existing Model", width=25, font=("Arial", 16), command=self.open_load_window).pack(pady=10)

    def open_train_window(self):
        """Open a new window to train a model."""
        new_win = tk.Toplevel(self.root)
        TrainingUI(new_win)

    def open_load_window(self):
        """Open a new window to load a saved model."""
        new_win = tk.Toplevel(self.root)
        ModelLoaderUI(new_win)
