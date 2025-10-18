import torch
from torch import nn

class CNN_MNIST(nn.Module):
    def __init__(self):
        super().__init__()

        self.FeatureExtractor10 = nn.Sequential(
            nn.Conv2d(1, 3, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(3, 16, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, 0),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.FeatureExtractor28 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, 1, 0),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, 1, 0),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 256, 3, 1, 0),
            nn.ReLU(),
        )

        self.Clasifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )


    def forward(self, x):
        x = self.FeatureExtractor10(x)
        x = self.FeatureExtractor28(x)      
        x = x.view(x.size(0), -1)
        x = self.Clasifier(x)
        return x
    

if __name__ == "__main__":
    model = CNN_MNIST()
    
    img = torch.randn(1, 1, 50, 50)
    y = model(img)
    print(y.shape)

    from thop import profile
    flops, params = profile(model, inputs=(img, ))
    print(f"Gflops: {flops / 10**9}, Params: {params}")



