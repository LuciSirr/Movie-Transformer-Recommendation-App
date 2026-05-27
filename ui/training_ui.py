# Project: Neural Network With Attention
# Author: Lucia Šírová (xsirov01)
# File: training_ui.py

import tkinter as tk
from tkinter import filedialog
import threading
import random

from model import Model
from train import Trainer
from data_preprocess import DataPreprocessor


class TrainingUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Movie Transformer Trainer")
        self.root.geometry("650x1000")

        # Dataset paths
        self.movies_path = tk.StringVar(value="./data/movies.csv")
        self.ratings_path = tk.StringVar(value="./data/ratings.csv")
        self.top_k = tk.StringVar(value="100")
        self.max_users = tk.StringVar(value="200")

        # Model hyperparameters
        self.d_model = tk.StringVar(value="32")
        self.max_seq_len = tk.StringVar(value="10")
        self.num_heads = tk.StringVar(value="2")
        self.d_ff = tk.StringVar(value="64")
        self.dropout = tk.StringVar(value="0.1")
        self.use_causal_mask = tk.BooleanVar(value=True)

        # Training hyperparameters
        self.learning_rate = tk.StringVar(value="0.001")
        self.epochs = tk.StringVar(value="50")
        self.batch_size = tk.StringVar(value="16")

        # Loaded data
        self.movies = None
        self.ratings = None
        self.id_to_idx = None
        self.idx_to_id = None

        self.model = None

        self.stop_requested = False

        self.build_ui()

    def build_ui(self):
        """Create all model training config UI elements."""
        
        # Dataset selection
        tk.Label(self.root, text="Movies CSV:", font=("Arial", 16)).pack()
        tk.Entry(self.root, textvariable=self.movies_path, width=60, font=("Arial", 16)).pack()
        tk.Button(self.root, text="Browse", command=self.pick_movies, font=("Arial", 16)).pack(pady=5)

        tk.Label(self.root, text="Ratings CSV:", font=("Arial", 16)).pack()
        tk.Entry(self.root, textvariable=self.ratings_path, width=60, font=("Arial", 16)).pack()
        tk.Button(self.root, text="Browse", command=self.pick_ratings, font=("Arial", 16)).pack(pady=5)

        tk.Label(self.root, text="Top-K movies to train on:", font=("Arial", 16)).pack()
        tk.Entry(self.root, textvariable=self.top_k, width=10, font=("Arial", 16)).pack()
        
        tk.Label(self.root, text="Number of user sequences:", font=("Arial", 16)).pack()
        tk.Entry(self.root, textvariable=self.max_users, width=10, font=("Arial", 16)).pack()

        tk.Button(self.root, text="Load Dataset", command=self.load_dataset, font=("Arial", 16)).pack(pady=10)

        ## Model hyperparameters
        tk.Label(self.root, text="Model Hyperparameters", font=("Arial", 20, "bold")).pack()
        frame_m = tk.Frame(self.root)
        frame_m.pack()

        labels = ["d_model", "max_seq_len", "num_heads", "d_ff", "dropout_rate"]
        vars_ = [self.d_model, self.max_seq_len, self.num_heads, self.d_ff, self.dropout]

        for i, (lbl, var) in enumerate(zip(labels, vars_)):
            tk.Label(frame_m, text=lbl, font=("Arial", 16)).grid(row=i, column=0, sticky="w")
            tk.Entry(frame_m, textvariable=var, width=10, font=("Arial", 16)).grid(row=i, column=1)

        tk.Checkbutton(frame_m, text="Use Causal Mask",variable=self.use_causal_mask, font=("Arial", 16)).grid(row=5, columnspan=2, pady=5)


        # Training hyperparameters
        tk.Label(self.root, text="Training Parameters", font=("Arial", 20, "bold")).pack()
        frame_t = tk.Frame(self.root)
        frame_t.pack()

        tk.Label(frame_t, text="Learning rate", font=("Arial", 16)).grid(row=0, column=0)
        tk.Entry(frame_t, textvariable=self.learning_rate, width=10, font=("Arial", 16)).grid(row=0, column=1)

        tk.Label(frame_t, text="Epochs", font=("Arial", 16)).grid(row=1, column=0)
        tk.Entry(frame_t, textvariable=self.epochs, width=10, font=("Arial", 16)).grid(row=1, column=1)

        tk.Label(frame_t, text="Batch size", font=("Arial", 16)).grid(row=2, column=0)
        tk.Entry(frame_t, textvariable=self.batch_size, width=10, font=("Arial", 16)).grid(row=2, column=1)

        # Star/stop/save Buttons
        tk.Button(self.root, text="Start Training", command=self.train_clicked, bg="green", fg="white", font=("Arial", 16)).pack(pady=5)
        
        tk.Button(self.root, text="Stop Training", command=self.stop_training, bg="red", fg="white", font=("Arial", 16)).pack(pady=5)

        tk.Button(self.root, text="Save Model", command=self.save_clicked, font=("Arial", 16)).pack(pady=5)

        # Log window
        self.log = tk.Text(self.root, height=15)
        self.log.pack(fill="both", expand=True)

    def log_write(self, msg):
        """Append a log message to the bottom of the log window."""
        self.log.insert(tk.END, msg + "\n")
        self.log.see(tk.END)

    def pick_movies(self):
        """Choose movies CSV file."""
        self.movies_path.set(filedialog.askopenfilename())

    def pick_ratings(self):
        """Choose ratings CSV file."""
        self.ratings_path.set(filedialog.askopenfilename())

    def stop_training(self):
        self.stop_requested = True
        self.log_write("Stop requested...")


    def load_dataset(self):
        try:
            top_k = int(self.top_k.get())
            max_len = int(self.max_seq_len.get())
            pre = DataPreprocessor(
                movies_path=self.movies_path.get(),
                ratings_path=self.ratings_path.get(),
                max_seq_len=max_len,
                top_k_movies=top_k
            )

            movies = pre.load_movies()
            ratings = pre.load_ratings()

            movie_ids_kept = {r.movie_id for r in ratings}
            movies = [m for m in movies if m.movie_id in movie_ids_kept]

            id_to_idx, idx_to_id = pre.remap_movie_ids(movies)

            self.movies = movies
            self.ratings = ratings
            self.id_to_idx = id_to_idx
            self.idx_to_id = idx_to_id

            self.log_write(f"Loaded {len(movies)} movies and {len(ratings)} ratings.")
            self.log_write(f"Classes: {len(id_to_idx)}")

        except Exception as e:
            self.log_write(f"Dataset load error: {e}")

    def train_clicked(self):
        """Start model training."""
        if self.movies is None:
            self.log_write("Load dataset first!")
            return

        threading.Thread(target=self.train_model, daemon=True).start()

    def train_model(self):
        """Training execution."""
        try:
            pre = DataPreprocessor(
                movies_path=self.movies_path.get(),
                ratings_path=self.ratings_path.get(),
                max_seq_len=int(self.max_seq_len.get()),
                top_k_movies=int(self.top_k.get())
            )

            max_users=int(self.max_users.get())
            user_sequences = pre.build_sequences(self.ratings)
            users = list(user_sequences.keys())
            random.shuffle(users)

            if (max_users > len(users)):
                self.log_write(f"Data only contains {len(users)} users.")
                self.log_write(f"Training will be performed on {len(users)} users.")

            users = users[:min(max_users, len(users))]
            split = int(0.8 * len(users))

            train_users = users[:split]
            val_users = users[split:]

            train_X = []
            train_y = []
            val_X = []
            val_y = []

            for u in train_users:
                Xp, yp = pre.build_dataset({u: user_sequences[u]}, self.id_to_idx)
                train_X.extend(Xp)
                train_y.extend(yp)

            for u in val_users:
                Xv, yv = pre.build_dataset({u: user_sequences[u]}, self.id_to_idx)
                val_X.extend(Xv)
                val_y.extend(yv)

            # Create model
            self.model = Model(
                num_movies=len(self.id_to_idx),
                d_model=int(self.d_model.get()),
                max_seq_len=int(self.max_seq_len.get()),
                num_heads=int(self.num_heads.get()),
                d_ff=int(self.d_ff.get()),
                dropout_rate=float(self.dropout.get()),
                use_causal_mask=self.use_causal_mask.get()
            )

            # Create trainer
            trainer = Trainer(
                model=self.model,
                lr=float(self.learning_rate.get()),
                num_epochs=int(self.epochs.get()),
                batch_size=int(self.batch_size.get()),
            )

            self.log_write("Training started...")

            # reset each time training starts
            self.stop_requested = False

            trainer.train(
                train_X,
                train_y,
                progress_callback=lambda msg: self.root.after(0, self.log_write, msg),
                stop_flag=lambda: self.stop_requested
            )

            val_loss, acc = trainer.validate(val_X, val_y, top_k=5)
            self.log_write(f"Validation: loss={val_loss:.4f}, top-5 acc={acc*100:.2f}%")
            self.log_write("Click Save model to save your model.")

        except Exception as e:
            self.log_write(f"Training error: {e}")

    def save_clicked(self):
        """Save trained model to .npz file."""
        if self.model is None:
            self.log_write("No model to save.")
            return

        path = filedialog.asksaveasfilename(defaultextension=".npz")
        if path:
            self.model.save( path)
            self.log_write(f"Model saved to {path}")

