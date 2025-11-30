# Originally written in Google Colab - Link: https://colab.research.google.com/drive/1GDwhn3bzXdBkoslzPlk8OXw71wXjBkiI?usp=sharing

# login to hugging face using a token

from getpass import getpass
import os

# Prompt for token and store it in an environment variable
hf_token = getpass("Enter your Hugging Face Token: ")
os.environ["HUGGINGFACEHUB_TOKEN"] = hf_token
# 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

%%capture
!pip install transformers
!pip install datasets
!pip install evaluate
!pip install accelerate
!pip install torch
!pip install torchvision

# Mount to G Drive
from google.colab import drive
drive.mount('/content/drive')

!pip install transformers datasets torch torchvision

# Utilise better GPU from pro
gpu_info = !nvidia-smi
gpu_info = '\n'.join(gpu_info)
if gpu_info.find('failed') >= 0:
  print('Not connected to a GPU')
else:
  print(gpu_info)

# Utilise better memory from pro
from psutil import virtual_memory
ram_gb = virtual_memory().total / 1e9
print('Your runtime has {:.1f} gigabytes of available RAM\n'.format(ram_gb))

if ram_gb < 20:
  print('Not using a high-RAM runtime')
else:
  print('You are using a high-RAM runtime!')

import shutil
import os

source_path = '/content/drive/MyDrive/ViT_CNN_Sudoku_Solver/ViT_CNN_model.ipynb' # Correct path to the notebook file
destination_path = '/content/'

try:
    shutil.copy(source_path, destination_path)
    print(f"Successfully copied '{source_path}' to '{destination_path}'")
except FileNotFoundError:
    print(f"Error: The file '{source_path}' was not found.")
except Exception as e:
    print(f"An error occurred: {e}")

#Create a dataset locally - Used in training and testing locally

import os
import random
import numpy as np
from PIL import Image, ImageDraw

def draw_sudoku_grid(grid_size=9, image_size=224, background_color=(255,255,255), line_color=(0,0,0)):
    """
    Create an empty Sudoku grid (9x9) on a blank image of size (image_size x image_size).
    """
    img = Image.new("RGB", (image_size, image_size), color=background_color)
    draw = ImageDraw.Draw(img)

    cell_size = image_size // grid_size
    for i in range(grid_size+1):
        line_width = 1
        if i % 3 == 0:
            line_width = 3
        x = i * cell_size
        draw.line([(x, 0), (x, image_size)], fill=line_color, width=line_width)
        y = i * cell_size
        draw.line([(0, y), (image_size, y)], fill=line_color, width=line_width)
    return img

def fill_sudoku_digits(img, complete=True):
    """
    Fill random digits (1..9) into the 9x9 grid.
    - If complete=True, fill all cells with digits.
    - If complete=False, fill only ~ half the cells.
    """
    draw = ImageDraw.Draw(img)
    image_size = img.size[0]
    cell_size = image_size // 9
    for row in range(9):
        for col in range(9):
            fill_cell = True
            if not complete:
                # fill only about half
                if random.random() < 0.5:
                    fill_cell = False
            if fill_cell:
                digit = str(random.randint(1,9))
                x = col * cell_size + cell_size//3
                y = row * cell_size + cell_size//6
                draw.text((x,y), digit, fill=(0,0,0))
    return img

def create_sudoku_image(image_size=224, is_complete=True):
    """
    Create a single Sudoku image with random digits:
      - is_complete=True => every cell has a digit
      - is_complete=False => half the cells are blank
    """
    img = draw_sudoku_grid(grid_size=9, image_size=image_size)
    img = fill_sudoku_digits(img, complete=is_complete)
    return img

def generate_and_save_sudoku_images(num_samples=100, image_size=224, output_dir="sudoku_data"):
    """
    Generate 'num_samples' Sudoku images, half labeled 'complete' and half 'incomplete',
    and save them locally in subfolders:
      output_dir/complete/
      output_dir/incomplete/
    """
    # Make the subdirectories
    complete_dir = os.path.join(output_dir, "complete")
    incomplete_dir = os.path.join(output_dir, "incomplete")
    os.makedirs(complete_dir, exist_ok=True)
    os.makedirs(incomplete_dir, exist_ok=True)

    for i in range(num_samples):
        # We'll randomly pick is_complete
        is_complete = (random.random() < 0.5)
        img = create_sudoku_image(image_size=image_size, is_complete=is_complete)
        # Decide label directory
        if is_complete:
            label_name = "complete"
        else:
            label_name = "incomplete"

        # Construct file path
        file_path = os.path.join(output_dir, label_name, f"sudoku_{i}_{label_name}.png")
        img.save(file_path)
        print(f"Saved: {file_path}")

# Example usage: Generate 200 images
generate_and_save_sudoku_images(num_samples=200, image_size=224, output_dir="sudoku_data")
print("Done generating images.")

# Python Program to solve Sudoku problem

# Function to check if it is safe to place num at mat[row][col]
def isSafe(mat, row, col, num):
    # Check if num exists in the row
    for x in range(9):
        if mat[row][x] == num:
            return False

    # Check if num exists in the col
    for x in range(9):
        if mat[x][col] == num:
            return False

    # Check if num exists in the 3x3 sub-matrix
    startRow = row - (row % 3)
    startCol = col - (col % 3)

    for i in range(3):
        for j in range(3):
            if mat[i + startRow][j + startCol] == num:
                return False

    return True

# Function to solve the Sudoku problem
def solveSudokuRec(mat, row, col):
    if row >= 9:
        return True  # Fully solved
    if col >= 9:
        return solveSudokuRec(mat, row + 1, 0)

    if mat[row][col] != 0:
        return solveSudokuRec(mat, row, col + 1)

    for num in range(1, 10):
        if isSafe(mat, row, col, num):
            #print(f"Trying {num} at ({row}, {col})")
            mat[row][col] = num
            if solveSudokuRec(mat, row, col + 1):
                return True
            #print(f"Backtracking at ({row}, {col})")
            mat[row][col] = 0  # Backtrack

    return False

def solveSudoku(mat):
    if solveSudokuRec(mat, 0, 0):
        return mat  # Return the solved matrix if successful
    else:
        return None  # Return None if no solution is found

# Test grid
if __name__ == "__main__":
    mat = [
        [5, 3, 0, 0, 7, 0, 0, 0, 0],
        [6, 0, 0, 1, 9, 5, 0, 0, 0],
        [0, 9, 8, 0, 0, 0, 0, 6, 0],
        [8, 0, 0, 0, 6, 0, 0, 0, 3],
        [4, 0, 0, 8, 0, 3, 0, 0, 1],
        [7, 0, 0, 0, 2, 0, 0, 0, 6],
        [0, 6, 0, 0, 0, 0, 2, 8, 0],
        [0, 0, 0, 4, 1, 9, 0, 0, 5],
        [0, 0, 0, 0, 8, 0, 0, 7, 9]
    ]

    solveSudoku(mat)

    # Print solution as grid
    for row in mat:
        print(" ".join(map(str, row)))

  import os
import random
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from datasets import load_dataset, Dataset
from transformers import AutoImageProcessor, ViTForImageClassification, Trainer, TrainingArguments
import evaluate

# Import dataset from huggingface
#ds_name = 'deanrhowe87/sudoku_data_small'
#ds_raw = load_dataset(ds_name, split="train") # Load unchanged data

# Function for splitting images into smaller images for grid
def chunk_sudoku(example, gridSize):
  grid_size = gridSize
  raw_label = example['label']
  # Check if label starts with a string - Checks against value of zero, else one
  if isinstance(raw_label, str):
    puzzle_label = 0 if raw_label.startswith('0') else 1
  else:
    # If the label is an integer then use as label
    puzzle_label = int(raw_label)

  # If the image from example dict is not PIL image, convert
  img = example['image']
  if not isinstance(img, Image.Image):
    img = Image.fromarray(img)  # Convert from nparray

  # Work out the cropped image cell dimensions
  W, H = img.size # Get total width & height of image
  cell_w = W // grid_size # Cell Width calculated for 9x9 grid
  cell_h = H // grid_size # Cell Height calculated for 9x9 grid

  # Split the image into cells
  rows_out = [] # Empty list to store cropped images
  for rows in range(grid_size): # Loop through number of rows
    for columns in range(grid_size):  # Loop through number of columns
      # Calculate the bounding box for each cell being cropped based on the num of cols and rows
      left = columns * cell_w
      top = rows * cell_h
      right = left + cell_w
      bottom = top + cell_h
      # Crop the image into cells
      sub_img = img.crop((left, top, right, bottom))
      # Store the cropped images into a dictionary
      rows_out.append({
          'image': sub_img, # Cell img
          'row': rows, # Row index
          'col': columns, # Col index
          'label': puzzle_label # Label for the cell (Should be the same for all cells from the image)
      })
  # Returns dict
  return rows_out

# Convert dataset into segmented images
# Also used to pass into CNN for final digit recognition
all_sub_rows = []
for puzzle in ds_raw: # Iterate through dataset and segment each image into dict of sub_rows 9x9 (81 images)
  sub_81 = chunk_sudoku(puzzle, 9)
  all_sub_rows.extend(sub_81)

ds_chunked = Dataset.from_list(all_sub_rows)

# Print example of a sub-row
print(f"Example of a sub-row: {ds_chunked[0]}")

# Transform each sub_row with the AutoImageProcessor
model_checkpoint = "google/vit-base-patch16-224"
image_processor = AutoImageProcessor.from_pretrained(model_checkpoint, use_fast=True)

def transform_cell(example):
    pil_img = example["image"]
    # Check to ensure image has RGB values for depth value
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    proc_out = image_processor(images=pil_img, return_tensors="pt")
    pixel_values = proc_out["pixel_values"].squeeze(0)  # shape [3,224,224]

    return {
        "pixel_values": pixel_values,
        "row": example["row"],
        "col": example["col"],
        "labels": example["label"]
    }

# transform each sub image to RGB pixel values with new row and column labels
#ds_chunked = ds_chunked.map(transform_cell, batched=False)

# Filter out invalid data
def filter_no_pixel(example):
    return example["pixel_values"] is not None

#ds_chunked = ds_chunked.filter(filter_no_pixel)

# final format for the dataset
#ds_chunked.set_format(type="torch", columns=["pixel_values","row","col","labels"])
# print out examples for debugging
#print("Final columns:", ds_chunked.column_names)
#print("Example row =>", ds_chunked[0])

# Split data into Train and Validation
split_ds = ds_chunked.train_test_split(test_size=0.2, seed=42)
train_ds = split_ds['train'] # Training data
val_ds = split_ds['test'] # Validation data

# Print out sizes
print(f"Train size: {len(train_ds)} - Val size: {len(val_ds)}")

# Define a custom ViT with row and column embeddings
class SudokuViTWithEmbeddings(nn.Module):
    # initialise ViT model
    def __init__(self,
                 base_model_name="google/vit-base-patch16-224",
                 num_labels=2,
                 hidden_dim=768,
                 use_box=False):
        super().__init__()
        # Base ViT from pretrained model
        self.base_vit = ViTForImageClassification.from_pretrained(
            base_model_name,
            ignore_mismatched_sizes=True,
            num_labels=num_labels
        )

        # Adding custom id2label mapping as labels being saved as LABEL_0
        # and LABEL_1
        self.base_vit.config.id2label = {
            0: "Occupied Cell",
            1: "Empty Cell"
        }

        self.base_vit.config.label2id = {v: k for k, v in self.base_vit.config.id2label.items()}

        # Set hidden dimension size
        self.hidden_dim = self.base_vit.config.hidden_size

        # row & col embeddings for spatial awareness
        self.row_embed = nn.Embedding(9, self.hidden_dim)
        self.col_embed = nn.Embedding(9, self.hidden_dim)

        # Box embedding for use with 3x3 sub sections in sudoku puzzle
        self.use_box = use_box
        if self.use_box:
            self.box_embed = nn.Embedding(9, self.hidden_dim)

        # fusion layer to add row+col (and maybe box) to the hidden dim layer
        if self.use_box:
            input_dim = 3 * self.hidden_dim # Box embedding active
        else:
            input_dim = 2 * self.hidden_dim # No box embedding
        self.fusion = nn.Linear(input_dim, self.hidden_dim)
    # Redefine forward pass
    def forward(self,
                pixel_values=None,
                row=None,
                col=None,
                box=None,
                labels=None):
        # Pass image through pretrained ViT
        outputs = self.base_vit.vit(
            pixel_values=pixel_values,
            return_dict=True, # Return output as dict obj
            output_hidden_states=True # Include intermediate hidden states in output
        )
        hidden_states = outputs.last_hidden_state  # shape [Batch size, Num Labels+1, hidden_dim]
        cls_token = hidden_states[:, 0:1, :] # Extract the CLS token for global representation of the image - Classification
        patch_tokens = hidden_states[:, 1:, :] # Extract Patch Tokens for localised representations

        # row and column vectors for spacial information
        row_vec = self.row_embed(row) # [B,hidden_dim]
        col_vec = self.col_embed(col) # [B,hidden_dim]

        # If box is being used then embed and concatonate with row and column embeddings
        if self.use_box and box is not None:
            box_vec = self.box_embed(box)
            concat_vec = torch.cat([row_vec, col_vec, box_vec], dim=-1) # [B, 3*hidden_dim]
        else:
            concat_vec = torch.cat([row_vec, col_vec], dim=-1)          # [B, 2*hidden_dim]

        # Fuse the spatial information and squeeze to match the CLS token shape for classification
        fused_vec = self.fusion(concat_vec).unsqueeze(1) # [B,1,hidden_dim]
        # add fused_vec to cls_token
        cls_token = cls_token + fused_vec
        # Final tokens concatonated
        final_tokens = torch.cat([cls_token, patch_tokens], dim=1) # [B,N+1,hidden_dim]
        # Extract the modified CLS token and pass through classification head of ViT
        pooled_output = final_tokens[:, 0, :]
        logits = self.base_vit.classifier(pooled_output)

        # Loss calculation using Cross Entropy Loss then reshape the logits and flatten the labels
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.base_vit.config.num_labels), labels.view(-1))
        return {"loss": loss, "logits": logits}

# Collate function, metric calculation, and training setup
def collate_fn(batch):
    pixel_values = torch.stack([b["pixel_values"] for b in batch])  # [B,3,224,224]
    row_t = torch.tensor([b["row"] for b in batch], dtype=torch.long)
    col_t = torch.tensor([b["col"] for b in batch], dtype=torch.long)
    labels = torch.tensor([b["labels"] for b in batch], dtype=torch.long)
    return {
        "pixel_values": pixel_values,
        "row": row_t,
        "col": col_t,
        "labels": labels
    } # Return batch dict obj

# Load accuracy metric
metric_accuracy = evaluate.load('accuracy')

# Compute metrics - Computes accuracy
def compute_metrics(eval_pred):
  logits, label_ids = eval_pred # Take the logits and labels from eval_pred
  pred = np.argmax(logits, axis=-1) # Convert logits into class pred
  return metric_accuracy.compute(predictions=pred, references=label_ids) # returns the computed accuracy score

# Initialise the SudokuViTWithEmbeddings model
model = SudokuViTWithEmbeddings(
    base_model_name = model_checkpoint,
    num_labels = 2,
    hidden_dim = 768,
    use_box = False
)

# Define the training arguments
#training_args = TrainingArguments(
#    output_dir='./sudoku_embed_results', # save trained model results here
#    per_device_train_batch_size=4, # batch size of 4 per GPU/TPU
#    num_train_epochs=1, # Train for just 1 epoch
#    eval_strategy='steps',
#    eval_steps = 10, # Evaluate model every 10 steps
#    logging_steps = 10, # Log training loss every 10 steps
#    save_steps = 20, # Save model every 20 steps
#    bf16 = True, # Enable bfloat16 precision
#    fp16 = False,
#    learning_rate = 5e-5,
#    load_best_model_at_end = True, # Load best performing model after training
#    report_to = 'none', # Disable logging to external platforms
#    dataloader_pin_memory = True # Improve mem efficiency during training
#)

# Initialise trainer
#trainer = Trainer(
#    model = model,
#    args = training_args,
#    data_collator = collate_fn, # Use collate_fn to format batches
#    compute_metrics = compute_metrics, # Calculate accuracy
    # Sets datasets
#    train_dataset = train_ds,
#    eval_dataset = val_ds,
#)

# Train and evaluate
train_results = trainer.train()
trainer.save_model()
metrics = trainer.evaluate(val_ds)
print(f"Validation Metrics: {metrics}")

# Save model to drive
save_path = '/content/drive/MyDrive/saved_vit/trained_model_03.pth' # Change save path to point to a file instead of a directory

torch.save(model.state_dict(), save_path)

# Load and train CNN model
import torchvision.models as models
import torch.nn as nn
import torch.optim as optim
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Load CNN Model
CNN_model = models.resnet18(pretrained=True)
num_classes = 11 # Set number of classes (out_features)

# Set out_features for FC layer
CNN_model.fc = nn.Linear(CNN_model.fc.in_features, num_classes)

# Freeze all layers apart from classifier layer
for param in CNN_model.parameters():
    param.requires_grad = False

for param in CNN_model.fc.parameters():
    param.requires_grad = True

# Define loss function and optimiser
criterion = nn.CrossEntropyLoss() # More than binary class
optimizer = optim.Adam(CNN_model.fc.parameters(), lr=0.001) # Only optimise the FC layer

# Move the CNN to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CNN_model.to(device)

# Define transform
transform = transforms.Compose([
    transforms.Resize((224, 224)), # Resize to 244x244 for ResNet
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # ImageNet norm
])

# Load dataset
train_dataset = datasets.ImageFolder(root='/content/MNIST_dataset/trainingSet', transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_dataset = datasets.ImageFolder(root='/content/MNIST_dataset/trainingSet', transform=transform)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Train cNN
num_epochs = 5

def train_cnn(model, epochs, train_loader, val_loader, device):
  for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
      images = images.to(device)
      labels = labels.to(device)

      optimizer.zero_grad() # Clear previous gradients
      outputs = model(images) # Forward pass
      loss = criterion(outputs, labels) # calculate loss
      loss.backward() # Back propagation
      optimizer.step() # update weights

      running_loss += loss.item() # update running loss

    # Calculate average loss and print out training details
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")


  # Evaluate model
  model.eval()
  correct = 0
  total = 0

  with torch.no_grad():
    for images, labels in val_loader:
      images = images.to(device)
      labels = labels.to(device)

      outputs = model(images)
      _, predicted = torch.max(outputs.data, 1) # Get class with highest prob
      total += labels.size(0)
      correct += (predicted == labels).sum().item()

  accuracy = 100 * correct / total
  print(f"Validation AccuracyL {accuracy:.2f}%")

train_cnn(CNN_model, num_epochs, train_loader, val_loader, device)

# Fine tune (if needed)
for param in CNN_model.parameters():
    param.requires_grad = True

optimizer = optim.Adam(CNN_model.parameters(), lr=1e-5) # Smaller LR to prevent overfitting
train_cnn(CNN_model, num_epochs, train_loader, val_loader, device)

# Save model to drive
save_path = '/content/drive/MyDrive/saved_cnn/trained_model_04.pth' # Change save path to point to a file instead of a directory

torch.save(CNN_model.state_dict(), save_path)

# Imports for the models
import os
import random
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from datasets import load_dataset, Dataset
from transformers import AutoImageProcessor, ViTForImageClassification, Trainer, TrainingArguments
import evaluate
import torchvision.models as models
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import tensorflow as tf

# Function to load ViT and CNN from saved state dicts
def load_sudoku_vit(model_path):
  model = SudokuViTWithEmbeddings()
  model.load_state_dict(torch.load(model_path))
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model.to(device)
  model.device = device
  return model

def load_digit_cnn(model_path):
  model = models.resnet18()
  num_classes = 11
  model.fc = nn.Linear(model.fc.in_features, num_classes)
  model.load_state_dict(torch.load(model_path))
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  model.to(device)
#  model.device = device
  return model

# Loading trained models from state dict
sudoku_vit_model = load_sudoku_vit('/content/drive/MyDrive/saved_vit/trained_model_03.pth')
digit_cnn_model = load_digit_cnn('/content/drive/MyDrive/saved_cnn/trained_model_04.pth')

# Functions to pass in individual images to both ViT and CNN models
#def predict_sudoku_vit(image_path, sudoku_vit_model):
#    # Preprocess the image
#    image = Image.open(image_path)
#    model_checkpoint = 'google/vit-base-patch16-224'
#    image_processor = AutoImageProcessor.from_pretrained(model_checkpoint, use_fast=True)
#
#    if image.mode != 'RGB':
#        image = image.convert('rgb')#
#
#    # Chunk images for classification (used in training)
#    image_chunks = chunk_sudoku({'image': image, 'label': 0}, 9)#
#
#    # Process each cell and make predictions
#    predictions = []
#    for chunk in image_chunks:
#        proc_out = image_processor(images=chunk['image'], return_tensors='pt')
#        pixel_values = proc_out['pixel_values'].squeeze(0).to(sudoku_vit_model.device)#

        # Make the prediction
#        input_data = {
#            'pixel_values': pixel_values.unsqueeze(0),
#            'row': torch.tensor(chunk['row']).unsqueeze(0).to(sudoku_vit_model.device),
#            'col': torch.tensor(chunk['col']).unsqueeze(0).to(sudoku_vit_model.device)
#        }
#        with torch.no_grad():
#            output = sudoku_vit_model(**input_data)

 #       predicted_class_idx = output['logits'].argmax(-1).item()
 #       predictions.append(
 #           (chunk['row'], chunk['col'], sudoku_vit_model.base_vit.config.id2label[predicted_class_idx])
  #      )

    # Print or process the predictions as needed
  #  for row, col, prediction in predictions:
  #      print(f"Cell ({row}, {col}): {prediction}")
  #  return predictions, image_chunks


def preprocess_digit_cnn(image_path, digit_cnn_model):
  # Load image
  image = Image.open(image_path).convert('RGB') # Convert image to RGB

  # Define transform
  transform = transforms.Compose([
      transforms.Resize((224, 224)),
      transforms.ToTensor(),
      transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
  ])

  # Define device for this function
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  # Use the device variable directly here
  image = transform(image).unsqueeze(0).to(device)  # Add batch dimension

  # Make the prediction
  with torch.no_grad():
      output = digit_cnn_model(image)
  prediction = torch.argmax(output).item()

  # Check for blank
  if prediction == 10:
    return 0

  # Print the predicted class
  print(f"Predicted digit: {prediction}")
  return prediction

# preprocess from PIL img
def preprocess_digit_cnn_from_img(image, digit_cnn_model):
    # Define transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        # Ensure the image is converted to RGB before normalization:
        transforms.Lambda(lambda image: image.convert('RGB')),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Define device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Apply transform to the PIL Image
    image = transform(image).unsqueeze(0).to(device)  # Add batch dimension

    # Make the prediction
    with torch.no_grad():
        output = digit_cnn_model(image)
    prediction = torch.argmax(output).item()

    # Check for blank
    if prediction == 10:
        prediction = 0

    # Print the predicted class
    #print(f"Predicted digit: {prediction}")
    return prediction

# Functions to pass in individual images to both ViT and CNN models
def predict_sudoku_vit(image_path, sudoku_vit_model, map):
    # Preprocess the image
    sudoku_map = map
    image = Image.open(image_path)
    model_checkpoint = 'google/vit-base-patch16-224'
    image_processor = AutoImageProcessor.from_pretrained(model_checkpoint, use_fast=True)

    if image.mode != 'RGB':
        image = image.convert('rgb')

    # Chunk images for classification (used in training)
    image_chunks = chunk_sudoku({'image': image, 'label': 0}, 9)

    # Process each cell and make predictions
    index_row = 0
    index_col = 0
    for chunk in image_chunks:
        proc_out = image_processor(images=chunk['image'], return_tensors='pt')
        pixel_values = proc_out['pixel_values'].squeeze(0).to(sudoku_vit_model.device)

        # Make the prediction
        input_data = {
            'pixel_values': pixel_values.unsqueeze(0),
            'row': torch.tensor(chunk['row']).unsqueeze(0).to(sudoku_vit_model.device),
            'col': torch.tensor(chunk['col']).unsqueeze(0).to(sudoku_vit_model.device)
        }
        with torch.no_grad():
            output = sudoku_vit_model(**input_data)

        predicted_class_idx = output['logits'].argmax(-1).item()

        digit = preprocess_digit_cnn_from_img(chunk['image'], CNN_model)

        sudoku_map[index_row][index_col] = digit if sudoku_vit_model.base_vit.config.id2label[predicted_class_idx] != 'Empty Cell' else 0
        index_col += 1
        if index_col == 9:
          index_col = 0
          index_row += 1
    return sudoku_map

    # Print or process the predictions as needed
    for row, col, prediction in predictions:
        print(f"Cell ({row}, {col}): {prediction}")
    return predictions, image_chunks

# Main Run
# Function to get image by row and col index
def get_image_by_index(image_list, row_index, col_index):
  for image_data in image_list:
    if image_data['row'] == row_index and image_data['col'] == col_index:
      return image_data['image']  # Return the image if found
  return None

# Function to take sudoku image and return the values as a 2D array
def sudoku_solver(img_path):
  # Empty sudoku map to store values passed from CNN
  sudoku_map = [
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0]
    ]

  # Open the image using PIL
  img = Image.open(img_path)

  # Return list of 81 sub images
  filled_map = predict_sudoku_vit(img_path, sudoku_vit_model, sudoku_map)
  # Print solution as grid
  print("Before solution:")
  for row in filled_map:
    print(" ".join(map(str, row)))
  print("After solution:")
  solved_sudoku_map = solveSudoku(filled_map)

  if not solved_sudoku_map:
    print("No solution exists")
    return solved_sudoku_map

  for row in solved_sudoku_map:
    print(" ".join(map(str, row)))

  return solved_sudoku_map
