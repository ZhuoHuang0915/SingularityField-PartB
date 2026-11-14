import numpy as np
import random
import torch
import torch.nn as nn

# Fixed seed applied whenever a network is built, so runs are reproducible.
RANDOM_SEED = 1234


def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


class TopNet(nn.Module):
    def __init__(self, nnSettings=None, inputDim=2):
        self.inputDim = inputDim;
        self.outputDim = 1;
        super().__init__();

        self.layers = nn.ModuleList();

        nnSettings = {} if nnSettings is None else nnSettings;
        hidden_layers = int(nnSettings.get('numLayers', 5));
        hidden_width = int(nnSettings.get('numNeuronsPerLyr', 20));
        set_seed(RANDOM_SEED);
        current_dim = self.inputDim;
        
        for lyr in range(hidden_layers): # define the layers
            l = nn.Linear(current_dim, hidden_width);
            nn.init.xavier_normal_(l.weight);
            nn.init.zeros_(l.bias);
            self.layers.append(l);
            current_dim = hidden_width;

        self.layers.append(nn.Linear(current_dim, self.outputDim));

        self.bnLayer = nn.ModuleList();
        for lyr in range(hidden_layers): # batch norm
            self.bnLayer.append(nn.BatchNorm1d(hidden_width));

    def forward(self, x):
        m = nn.LeakyReLU();
        ctr = 0;
        for layer in self.layers[:-1]: # forward prop
            x = m(self.bnLayer[ctr](layer(x)));
            ctr += 1;

        rawDensity = self.layers[-1](x).view(-1);
        return rawDensity;


class _ScalarFieldNetBase(nn.Module):
    def __init__(self, nnSettings=None, inputDim=2):
        super().__init__()
        self.inputDim = inputDim
        self.outputDim = 1

        nnSettings = {} if nnSettings is None else nnSettings
        set_seed(RANDOM_SEED)

        hidden_layers = int(nnSettings.get('numLayers', 5))
        hidden_width = int(nnSettings.get('numNeuronsPerLyr', 128))

        self.layers = nn.ModuleList()
        current_dim = self.inputDim
        for _ in range(hidden_layers):
            layer = nn.Linear(current_dim, hidden_width)
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.layers.append(layer)
            current_dim = hidden_width

        self.outLayer = nn.Linear(current_dim, self.outputDim)
        nn.init.xavier_normal_(self.outLayer.weight)
        nn.init.zeros_(self.outLayer.bias)
        self.activation = nn.SiLU()

    def forward(self, x):
        for layer in self.layers:
            x = self.activation(layer(x))
        value = self.outLayer(x).view(-1)
        return value


class PsiNet(_ScalarFieldNetBase):
    """
    Scalar-field network for psi(x, y).
    """
    def __init__(self, nnSettings=None, inputDim=2):
        super().__init__(nnSettings, inputDim)
