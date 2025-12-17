import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import numpy as np
import matplotlib.pyplot as plt

import copy
from time import time
import logging
import io
import base64

from fivedreg import data as data_module

import random

logger = logging.getLogger(__name__)

def set_seed(seed):
    """
    Set the random seed for reproducibility across torch, numpy, and random.

    Parameters:
        seed (int): Value passed into the random seed setting functions.
    """
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logger.info(f"Random seed set to {seed}")
    else:
        logger.info("No random seed set (random initialization)")


class DefineNeuralNetwork(nn.Module):
    def __init__(self, layers, input_size, output_size, dropout_rate=0.2):
        """
        Initialize a sequential feed forward regression network, with some dropout.

        Parameters:
            layers (list[int]): List of ints defining the number of hidden neurons in each layer of the network
            input_size (int): Dimensions of the feature data.
            output_size (int): Dimensions of the target data.  
            dropout_rate (float, optional): Probability of a hidden neuron being zeroed out during each batch. Defaults to 0.2. 
        """
        super(DefineNeuralNetwork, self).__init__()
        self.hidden_layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout_rate)

        current_dim = input_size #Set the input dimensions to be current layer to initialize the loop
        for hidden_dim in layers:
            self.hidden_layers.append(nn.Linear(current_dim, hidden_dim))  #loop through layers, set them to be the output of the the loop layer
            current_dim = hidden_dim #initialize current layer to be the input of the next layer
        self.output_layer = nn.Linear(current_dim, output_size) #final layer using the output of the last hidden layer as the input

    #Running the forward pass:
    def forward(self, x):
        """
        Computes the feed forward result of this neural network, using relu activation, and dropout defined in the class parameters.

        Parameters:
            x (torch.Tensor): Input tensor containing feature data. Shape: (batch_size, input_size).

        Returns:
            torch.Tensor: Output tensor containing model predictions. Shape: (batch_size, output_size).
        """
        for layer in self.hidden_layers:
            x = layer(x)
            x = torch.relu(x) #relu activation
            x = self.dropout(x) #dropout some of the hidden neurons to prevent overfitting
        x = self.output_layer(x)
        return x


class NeuralNetwork:
    def __init__(self, split_data, layers, input_dim, output_dim, lr_init=0.005, lr_patience=50, lr_decrease=0.5, l2factor=0.0001, dropout_rate=0):
        """
        Initialize and scale the data and optimizer for training and prediction.

        Parameters:
            split_data (tuple): Split data in the form of a tuple (X_train, X_val, X_test, y_train, y_val, y_test).
            layers (list[int]): List of ints defining the number of hidden neurons in each layer of the network
            input_dim (int): Number of input features of the data.
            output_dim (int): Number of output targets of the data.
            lr_init (float, optional): Initial learning rate paramater. This can be decreased over time by lr_decrease. Defaults to 0.001.
            lr_patience (int, optional): Number of epochs without an improvement until the learning rate is decreased. Defaults to 20.
            lr_decrease (float, optional): Factor by which the learning rate is scaled upon patience being reached. Defaults to 0.5.
            l2factor (float, optional): Lambda paramater for L2 regularization. Defaults to 0.0001.
            dropout_rate (float, optional): Probability of a hidden neuron being zeroed out during each batch. Defaults to 0.2.
        """
        
        # Standardize the data using data.py function
        X_train, X_val, X_test, y_train, y_val, y_test, scaler_X, scaler_y = data_module.standardize_data(split_data)
        
        # Store standardized data and scalers
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y

        self.input_dim = input_dim
        self.output_dim = output_dim 

        #Model initialization
        self.model = DefineNeuralNetwork(layers, self.input_dim, self.output_dim, dropout_rate)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr_init,weight_decay=l2factor)
        if lr_patience is not None and lr_decrease is not None:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', factor=lr_decrease, patience=lr_patience)
        else:
            self.scheduler = None 
        self.loss_funct = nn.MSELoss()
        self.training_time = 0
        self.best_val_loss = None
        self.epochs_trained = 0
        self.config = {
            "layers": layers,
            "input_dim": input_dim,
            "output_dim": output_dim,
            "lr_init": lr_init,
            "lr_patience": lr_patience,
            "lr_decrease": lr_decrease,
            "l2factor": l2factor,
            "dropout_rate": dropout_rate
        }

    
    def train_model(self, max_epochs=1000, batch_size=32, terminate_patience=150,  max_time = 600):
        """
        Train the model for up to max_epochs or max_time (whichever comes first) and terminate if there has not been a validation loss improvement for terminate_patience epochs.

        Parameters:
            max_epochs (int, optional): Mmaximum number of epochs to train over. Defaults to 1000.
            batch_size (int, optional): Number of samples per update. Defaults to 32.
            terminate_patience (int, optional): Number of epochs without a validation loss improvement before early stopping. Defaults to 100. 
            max_time (int, optional): Maximum number of seconds for training. Check runs after each epoch. Defaults to 600. 

        Returns:
            torch.nn.Module: The trained PyTorch model with the best validation loss.
        """

        #Add training paramaters to config
        self.config.update({
            "max_epochs": max_epochs,
            "batch_size": batch_size,
            "max_time": max_time
        })

        # Convert numpy data to tensors:
        X_train_tensor = torch.from_numpy(self.X_train).float()
        y_train_tensor = torch.from_numpy(self.y_train).float().view(-1, self.output_dim)
        X_val_tensor = torch.from_numpy(self.X_val).float()
        y_val_tensor = torch.from_numpy(self.y_val).float().view(-1, self.output_dim)

        #Implementing dataloader for batching
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        ###Initialization###
        train_losses = []
        val_losses = []
        lr_history = []
        best_model_state = copy.deepcopy(self.model.state_dict())
        best_loss = float('inf')
        epoch = 1
        terminate = False
        best_epoch = 0
        start_time = time()
        #####################

        logger.info("Starting training...")
        while not terminate:
            self.model.train()
            batch_losses = []

            for batch_X, batch_y in train_loader: #Training in batches
                    #Feed forward:
                    self.optimizer.zero_grad(set_to_none=True)
                    predictions = self.model(batch_X)
                    loss = self.loss_funct(predictions, batch_y)
                    #Backprop:
                    loss.backward()
                    self.optimizer.step()
                    batch_losses.append(loss.item())

            #Record average training loss
            train_losses.append(np.mean(batch_losses))

            #Validation
            self.model.eval()
            with torch.inference_mode():
                val_preds = self.model(X_val_tensor)
                val_loss = self.loss_funct(val_preds, y_val_tensor)
                val_losses.append(val_loss.item())

            if val_loss.item() < best_loss:
                best_loss = val_loss.item()
                best_model_state = copy.deepcopy(self.model.state_dict())
                best_epoch = epoch

            
            if self.scheduler is not None:
                self.scheduler.step(val_loss) #This will decrease the lr if the lr patience is reached
            current_lr = self.optimizer.param_groups[0]['lr']
            lr_history.append(current_lr)

            # Log some of the results so that training can be monitored
            if (epoch) % 20 == 0:
                logger.info(f"Epoch {epoch}/{max_epochs} | Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f} | LR: {current_lr:.2e}")

            
            # Terminate if there hasn't been any improvement
            if (terminate_patience is not None and epoch - best_epoch > terminate_patience):
                terminate = True
                logger.info(f"Terminating training. Epoch {epoch}: No val-loss improvement in {terminate_patience} epochs.")
            elif epoch == max_epochs:
                terminate = True
                logger.info(f"Terminating training. Epoch {epoch}: Max epochs reached. (Max Epochs: {max_epochs})")

            #Check time condition
            if max_time is not None and (time()-start_time) > max_time:
                terminate = True
                logger.info(f"Terminating training. Epoch {epoch}: Maximum time exceeded. (Max Time: {max_time}s)")

            epoch += 1


        self.training_time = round(time()-start_time)

        logger.info(f"Training completed in {self.training_time} s.")
        
        # Load the best weights back into the model
        self.model.load_state_dict(best_model_state)

        self.epochs_trained = epoch - 1
        self.best_val_loss = best_loss
        


        self.train_losses = train_losses
        self.val_losses = val_losses
        self.lr_history = lr_history
        
        return self


    def model_predict(self):
        """
        Make predictions on the test data based off of the model weights. Uses test data from the init tuple data.

        Returns:
            tuple: A tuple containing:
                - final_preds: (numpy.ndarray)
                - test_loss: (torch.Tensor)
        """
        # Handle empty test set
        if self.X_test.shape[0] == 0:
            raise ValueError("Test set is empty. Cannot make predictions on empty test data.")
        
        X_test_tensor = torch.from_numpy(self.X_test).float()
        y_test_tensor = torch.from_numpy(self.y_test).float().view(-1, self.output_dim)

        self.model.eval()
        with torch.inference_mode():
            final_preds_scaled = self.model(X_test_tensor)
            final_preds = self.scaler_y.inverse_transform(final_preds_scaled.numpy())
            loss_funct = nn.MSELoss()
            test_loss = loss_funct(final_preds_scaled,y_test_tensor)
        
        return final_preds, test_loss
        
    
    def predict_new(self, input_data):
        """
        Make prediction on some seperatley inputed feature data.

        Parameters:
            input_data (numpy.ndarray): Feature data. Shape: (n_samples, input_dim).

        Returns:
            numpy.ndarray: Final predictions.
        """

        # Scale the new data
        scaled_data = self.scaler_X.transform(input_data)
        
        # Convert to tensor
        input_tensor = torch.from_numpy(scaled_data).float()
        
        self.model.eval()
        with torch.inference_mode():
            preds = self.model(input_tensor)
            
        final_predictions = self.scaler_y.inverse_transform(preds.numpy())
        
        return final_predictions
    

    def predict_Vector(self, input_vector):
        """
        Make prediction on a user inputted vector.

        Parameters:
            input_data (numpy.ndarray): Feature data. Shape: (1,input_dim).

        Returns:
            float: Final prediction.
        """

        #scale the vector
        scaled_vector = self.scaler_X.transform(input_vector)

        #Convert to tensor
        input_tensor = torch.from_numpy(scaled_vector).float()

        self.model.eval()
        with torch.inference_mode():
            preds = self.model(input_tensor)
            
        final_prediction = self.scaler_y.inverse_transform(preds.numpy())
        
        return final_prediction


    def plot_loss(self):
        """
        Generates three plots:
        1. Loss + Learning Rate (dual axis)
        2. Loss only
        3. Learning Rate only

        Returns:
            dict: Dictionary containing base64 encoded strings for each plot.
                  Keys: 'loss_lr', 'loss', 'lr'
        """
        plots = {}

        # Helper function to create base64 string from plot
        def get_base64_plot():
            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            img_str = base64.b64encode(buf.read()).decode('utf-8')
            plt.close()
            return img_str

        epochs = range(1, len(self.train_losses) + 1)

        # 1. Loss + Learning Rate (Dual Axis)
        fig, ax1 = plt.subplots(figsize=(10, 6))

        color = 'tab:red'
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss (MSE)', color=color)
        ax1.plot(epochs, self.train_losses, label='Training Loss', color=color)
        ax1.plot(epochs, self.val_losses, label='Validation Loss', color='tab:orange', linestyle='--')
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.legend(loc='upper left')

        ax2 = ax1.twinx()  # instantiate a second axes that shares the same x-axis
        color = 'tab:blue'
        ax2.set_ylabel('Learning Rate', color=color)  # we already handled the x-label with ax1
        ax2.plot(epochs, self.lr_history, label='Learning Rate', color=color, linestyle=':')
        ax2.tick_params(axis='y', labelcolor=color)
        ax2.legend(loc='upper right')

        plt.title('Training/Validation Loss and Learning Rate')
        plots['loss_lr'] = get_base64_plot()

        # 2. Loss Only
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, self.train_losses, label='Training Loss', color='tab:red')
        plt.plot(epochs, self.val_losses, label='Validation Loss', color='tab:orange', linestyle='--')
        plt.xlabel('Epochs')
        plt.ylabel('Loss (MSE)', color=color)
        plt.title('Training and Validation Loss')
        plt.legend()
        plots['loss'] = get_base64_plot()

        # 3. Learning Rate Only
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, self.lr_history, label='Learning Rate', color='tab:blue', linestyle=':')
        plt.xlabel('Epochs')
        plt.ylabel('Learning Rate')
        plt.title('Learning Rate Schedule')
        plt.legend()
        plots['lr'] = get_base64_plot()

        return plots