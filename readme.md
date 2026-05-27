# Movie Transformer Recommendation App

This project is a small desktop application for training and using a movie recommendation model. It learns from user rating histories and predicts which movie is likely to come next in a sequence of movies.

The model is implemented from scratch with NumPy. Instead of using a deep learning framework, the project manually implements the main pieces of a Transformer-style neural network: embeddings, multi-head attention, causal masking, residual connections, layer normalization, a feed-forward block, softmax output, backpropagation, and Adam optimization.

The application uses Tkinter for the graphical interface. From the UI, you can load a dataset, train a new model, save it as a `.npz` file, load an existing model, build a movie sequence by searching movie titles, and request top-K next-movie predictions.

## What the Project Does

The project treats movie recommendation as a next-item prediction task.

For each user, their ratings are sorted by timestamp. The preprocessing step turns that history into training examples where the input is a fixed-length sequence of recently watched or rated movies, and the target is the next movie in the user's sequence.

For example, if a user history is:

```text
Toy Story -> Jumanji -> Heat -> Fargo
```

the project can create examples like:

```text
[Toy Story]                 -> Jumanji
[Toy Story, Jumanji]        -> Heat
[Toy Story, Jumanji, Heat]  -> Fargo
```

Shorter sequences are left-padded with `0`, which is reserved for padding. Movie IDs from the CSV files are remapped to contiguous internal indices so the neural network can use them as embedding indices.

## Main Features

- Tkinter desktop UI with separate windows for training and prediction.
- CSV loading for MovieLens-style `movies.csv` and `ratings.csv` files.
- Dataset preprocessing into user movie sequences.
- Optional filtering to the top-K most frequently rated movies.
- From-scratch Transformer-like model in NumPy.
- Causal attention mask so the model only attends to previous positions.
- Manual forward and backward passes.
- Adam optimizer implementation.
- Training progress log in the UI.
- Validation with top-5 accuracy.
- Save and load trained models as `.npz` files.
- Interactive prediction window with movie search and top-K recommendations.

## Project Structure

```text
.
|-- main.py                    # Starts the Tkinter application
|-- run.sh                     # Linux helper script for setup and launch
|-- requirements.txt           # Python dependency list
|-- data_preprocess.py         # CSV loading, movie ID remapping, sequence building
|-- model.py                   # Transformer-style model implemented with NumPy
|-- train.py                   # Adam optimizer and training/validation loop
|-- data/
|   |-- movies.csv             # Movie metadata
|   `-- ratings.csv            # User ratings with timestamps
|-- models/
|   `-- example_model.npz      # Example saved model
`-- ui/
    |-- start_menu.py          # Main menu window
    |-- training_ui.py         # Training configuration and progress UI
    |-- model_loader_ui.py     # Saved model loading UI
    `-- prediction_window.py   # Movie sequence builder and prediction UI
```

## Requirements

The Python dependency listed by the project is:

```text
numpy
```

The GUI also requires Tkinter. On many Linux systems, Tkinter is installed separately through the system package manager.

The included `run.sh` script is written for Debian/Ubuntu-like systems and installs:

- `python3-venv`
- `python3-pip`
- `python3-tk`

Because it uses `sudo apt update` and `sudo apt install`, it may ask for your password.

## How to Run

From the project root, run:

```bash
./run.sh
```

The script installs system dependencies, creates a virtual environment in `venv/`, installs Python packages from `requirements.txt`, and starts the app.

If your dependencies are already installed, you can also run:

```bash
python3 main.py
```

If `run.sh` is not executable, make it executable first:

```bash
chmod +x run.sh
```

## Using the Application

When the app opens, the start menu gives two options:

```text
Train a New Model
Load Existing Model
```

### Training a New Model

Choose `Train a New Model` to open the training window.

The default dataset paths are:

```text
./data/movies.csv
./data/ratings.csv
```

The training window lets you configure:

- `Top-K movies to train on`: keeps only the most frequently rated movies.
- `Number of user sequences`: limits how many users are used for training and validation.
- `d_model`: embedding and hidden size.
- `max_seq_len`: number of previous movies used as input.
- `num_heads`: number of attention heads.
- `d_ff`: hidden size of the feed-forward block.
- `dropout_rate`: dropout used during training.
- `Use Causal Mask`: prevents positions from attending to future positions.
- `Learning rate`, `Epochs`, and `Batch size`.

Typical workflow:

1. Click `Load Dataset`.
2. Adjust model and training settings if needed.
3. Click `Start Training`.
4. Watch the training log.
5. Click `Save Model` after training finishes.

Saved models use the `.npz` format and contain both the architecture settings and learned NumPy arrays.

### Loading a Model and Predicting

Choose `Load Existing Model` to open the model loader window.

Select:

- the `movies.csv` file,
- the `ratings.csv` file,
- a saved `.npz` model file.

After the model loads, the prediction window opens. Search for movies, add them to the current sequence, choose how many recommendations to return, and click `Predict`.

The app converts the selected movie sequence into the model's internal ID format, pads or truncates it to the model's `max_seq_len`, runs a forward pass, and displays the highest-probability next movies.

## Dataset Format

The project expects CSV files with MovieLens-style columns.

`movies.csv`:

```csv
movieId,title,genres
1,Toy Story (1995),Adventure|Animation|Children|Comedy|Fantasy
```

`ratings.csv`:

```csv
userId,movieId,rating,timestamp
1,1,4.0,964982703
```

Only `movieId`, `title`, `userId`, `rating`, and `timestamp` are used. Ratings are sorted by user and timestamp so each user's historical order can be turned into a sequence.

## Model Overview

The recommender is a single-block Transformer-style network:

1. Movie IDs are mapped to learned item embeddings.
2. Positional embeddings are added to preserve sequence order.
3. A multi-head self-attention block processes the sequence.
4. A causal mask can be applied so each position only sees earlier positions.
5. Residual connections and layer normalization stabilize the block.
6. A feed-forward network transforms each position.
7. The final hidden state is projected to a probability distribution over movies.
8. The model predicts the top-K movies with the highest probabilities.

Training uses cross-entropy loss for the true next movie and updates the model with Adam.

## Notes and Limitations

- This is an educational implementation, so the neural network code favors readability over performance.
- Training is CPU-only and can be slow for large datasets or large hyperparameter values.
- The model is trained on movie order, not rating value preference. The rating value is loaded, but the sequence prediction target is the next movie ID.
- Movie IDs are remapped during preprocessing. A saved model should be used with the same dataset and filtering settings used during training.
- The example model in `models/example_model.npz` can be used to try the loading and prediction flow.
