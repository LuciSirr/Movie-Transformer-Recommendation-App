# Project: Neural Network With Attention
# Author: Lucia Šírová (xsirov01)
# File: model_loader_ui.py

import tkinter as tk
from tkinter import filedialog

from data_preprocess import DataPreprocessor
from model import Model
from .prediction_window import PredictionWindow


class ModelLoaderUI:
    def __init__(self, root):
        """Constructs all model loader UI components."""
        self.root = root
        self.root.title("Load Model")
        self.root.geometry("650x500")

        self.movies_path = tk.StringVar(value="./data/movies.csv")
        self.ratings_path = tk.StringVar(value="./data/ratings.csv")
        self.model = None

        # Movies input
        tk.Label(root, text="Movies file:", font=("Arial", 16)).pack()
        tk.Entry(root, textvariable=self.movies_path, width=50, font=("Arial", 16)).pack()
        tk.Button(root, text="Browse", command=self.pick_movies, font=("Arial", 16)).pack(pady=5)

        # Ratings input
        tk.Label(root, text="Ratings file:", font=("Arial", 16)).pack()
        tk.Entry(root, textvariable=self.ratings_path, width=50, font=("Arial", 16)).pack()
        tk.Button(root, text="Browse", command=self.pick_ratings, font=("Arial", 16)).pack(pady=5)

        # Model loader
        tk.Button(root, text="Load Model File…", command=self.pick_model, font=("Arial", 16)).pack(pady=15)

        # Log output
        self.log = tk.Text(root, height=8, font=("Arial", 16))
        self.log.pack(fill="both", expand=True, pady=10)

    def pick_movies(self): 
        """Pick a movies CSV file."""
        self.movies_path.set(filedialog.askopenfilename())

    def pick_ratings(self): 
        """Pick a ratings CSV file."""
        self.ratings_path.set(filedialog.askopenfilename())

    def pick_model(self):
        """Load a trained model file and open prediction window."""
        path = filedialog.askopenfilename()
        if not path:
            return

        try:
            model = Model.load(path)  

            pre = DataPreprocessor(
                movies_path=self.movies_path.get(),
                ratings_path=self.ratings_path.get(),
                max_seq_len=model.max_seq_len,
                top_k_movies=model.num_movies
            )

            # Load movies and ratings
            movies = pre.load_movies()
            ratings = pre.load_ratings()

            # Keep only movies that appear in ratings
            movie_ids = {r.movie_id for r in ratings}
            movies = [m for m in movies if m.movie_id in movie_ids]

            # ID mapping
            id_to_idx, idx_to_id = pre.remap_movie_ids(movies)

            self.log.insert(tk.END, "Model successfully loaded!\n")

            # Open prediction window
            new_win = tk.Toplevel(self.root)
            PredictionWindow(new_win, model, idx_to_id, id_to_idx, movies)

        except Exception as e:
            self.log.insert(tk.END, f"ERROR: {e}\n")
