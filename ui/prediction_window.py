# Project: Neural Network With Attention
# Author: Lucia Šírová (xsirov01)
# File: prediction_window.py

import tkinter as tk
import numpy as np

class PredictionWindow:
    def __init__(self, root, model, idx_to_id, id_to_idx, movies):
        self.root = root
        self.root.title("Sequence Prediction")
        self.root.geometry("800x1000")
        
        self.model = model
        self.idx_to_id = idx_to_id
        self.id_to_idx = id_to_idx
        self.movies = movies

        self.sequence = []
        self.build_ui()

    def build_ui(self):
        """Construct all prediction window UI components."""
        tk.Label(self.root, text="Search Movie:", font=("Arial", 16)).pack()

        # Search field
        self.search_var = tk.StringVar()
        e = tk.Entry(self.root, textvariable=self.search_var, width=40, font=("Arial", 16))
        e.pack()
        e.bind("<KeyRelease>", self.update_search_results)

         # Search results listbox
        self.listbox = tk.Listbox(self.root, width=60, height=10, font=("Arial", 16))
        self.listbox.pack(pady=5)

        tk.Button(self.root, text="Add to Sequence", command=self.add_movie, font=("Arial", 16)).pack(pady=5)

        # Current sequence list
        tk.Label(self.root, text="Current Sequence:", font=("Arial", 16)).pack()
        self.seq_box = tk.Listbox(self.root, width=60, height=8, font=("Arial", 16))
        self.seq_box.pack()

        tk.Button(self.root, text="Clear Sequence", command=self.clear_seq, font=("Arial", 16)).pack(pady=5)

        # Prediction settings
        tk.Label(self.root, text="Top-K predictions:", font=("Arial", 16)).pack()
        self.k_var = tk.StringVar(value="5")
        tk.Entry(self.root, textvariable=self.k_var, width=5, font=("Arial", 16)).pack()

        # Output text area
        tk.Button(self.root, text="Predict", command=self.predict, font=("Arial", 16)).pack(pady=10)

        self.output = tk.Text(self.root, height=15, font=("Arial", 16))
        self.output.pack(fill="both", expand=True)
         # Initialize search results
        self.update_search_results()

    def update_search_results(self, event=None):
        """Update search results listbox as user types."""
        query = self.search_var.get().lower()
        self.listbox.delete(0, tk.END)

        for m in self.movies:
            if query in m.title.lower():
                self.listbox.insert(tk.END, f"{m.movie_id} | {m.title}")

    def add_movie(self):
        """Add the selected movie from search results to the sequence."""
        if not self.listbox.curselection():
            return
        
        item = self.listbox.get(self.listbox.curselection()[0])
        movie_id = int(item.split(" | ")[0])

        self.sequence.append(movie_id)
        self.seq_box.insert(tk.END, item)

    def clear_seq(self):
        """Clear the selected movie sequence."""
        self.sequence = []
        self.seq_box.delete(0, tk.END)

    def predict(self):
        """Run the model on the current sequence and display predictions."""
        if not self.sequence:
            return

        # Convert movie IDs to internal indices
        seq_internal = [self.id_to_idx[mid] for mid in self.sequence]

        max_len = self.model.max_seq_len

         # Ensure correct sequence length via left-padding
        if len(seq_internal) < max_len:
            seq_internal = [0] * (max_len - len(seq_internal)) + seq_internal
        else:
            seq_internal = seq_internal[-max_len:]

        seq_internal = np.array(seq_internal)

        # Number of predictions to return
        k = int(self.k_var.get())
        pred_idx, pred_probs = self.model.predict_next(seq_internal, top_k=k)

        # Display results
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, "Predictions:\n\n")

        order = 1
        for idx, prob in zip(pred_idx, pred_probs):
            real_id = self.idx_to_id[idx]
            title = next(m.title for m in self.movies if m.movie_id == real_id)
            self.output.insert(tk.END, f"{order}. {title} Probability={prob:.4f}\n")
            order += 1
