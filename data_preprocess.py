# Project: Neural Network With Attention
# Author: Lucia Šírová (xsirov01)
# File: data_preprocess.py

import csv
from dataclasses import dataclass
from collections import Counter

from typing import Dict, List, Tuple, Sequence

@dataclass
class Movie:
    movie_id: int
    title: str

@dataclass
class Rating:
    user_id: int
    movie_id: int
    rating: float
    timestamp: int

class DataPreprocessor:
    def __init__(self, movies_path: str, ratings_path: str, max_seq_len: int = 10, top_k_movies: int = None):
        self.movies_path = movies_path
        self.ratings_path = ratings_path
        self.max_seq_len = max_seq_len
        self.top_k_movies = top_k_movies

    def load_movies(self) -> list[Movie]:
        """Load movies from CSV file."""
        movies = []
        with open(self.movies_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                movies.append(
                    Movie(
                        movie_id=int(row["movieId"]),
                        title=row["title"]    
                    )
                )

        return movies

    def load_ratings(self) -> list[Rating]:
        """Load ratings from CSV file."""
        ratings = []
        with open(self.ratings_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                ratings.append(
                    Rating(
                        user_id=int(row["userId"]),
                        movie_id=int(row["movieId"]),
                        rating=float(row["rating"]),
                        timestamp=int(row["timestamp"])
                    )
                )

        # sort by user then timestamp
        ratings.sort(key=lambda r: (r.user_id, r.timestamp))

        # load only top k movies
        if self.top_k_movies is not None:
            # count movie popularity
            movie_counts = Counter(r.movie_id for r in ratings)
            top_movies = {mid for mid, _ in movie_counts.most_common(self.top_k_movies)}
            # filter ratings
            ratings = [r for r in ratings if r.movie_id in top_movies]

        return ratings

    def build_sequences(self, ratings: list[Rating]) -> dict[int, list[int]]:
        """Build sequences of movie IDs for each user."""
        user_sequences = {}
        for r in ratings:
            if r.user_id not in user_sequences:
                user_sequences[r.user_id] = []
            user_sequences[r.user_id].append(r.movie_id)
        return user_sequences

    def remap_movie_ids(self, movies: list[Movie]) -> tuple[dict[int, int], dict[int, int]]:
        """Remap movie IDs to contiguous indices starting from 1 (0 reserved for padding)."""
        unique_ids = sorted({m.movie_id for m in movies})
        id_to_idx = {mid: idx+1 for idx, mid in enumerate(unique_ids)}
        idx_to_id = {v: k for k, v in id_to_idx.items()}
        return id_to_idx, idx_to_id

    def build_dataset(self, user_sequences: Dict[int, Sequence[int]], id_to_idx: Dict[int, int]) -> Tuple[List[List[int]], List[int]]:
        """Build a next-item prediction dataset from user sequences."""
        X: List[List[int]] = [] # All user sequences
        y: List[int] = [] 
        L: int = self.max_seq_len  # Sequence length

        for seq in user_sequences.values():
            # Map movie IDs to class indices (skip unknown movies)
            # seq_idx: List[int], values between 1..V
            seq_idx = [id_to_idx[m] for m in seq if m in id_to_idx]

            # To have input, target we need at least 2 movies for the sequence
            if len(seq_idx) < 2:
                continue

            # Next-item prediction dataset
            for i in range(1, len(seq_idx)):
                target: int = seq_idx[i]           
                # Last up to L movies before i
                # max(0,i-L) so we dont index out of range
                window: List[int] = seq_idx[max(0, i - L):i]

                # Left-pad window to length L
                pad_len = L - len(window)
                input = ([0] * pad_len) + window

                X.append(input)
                y.append(target)
        return X, y