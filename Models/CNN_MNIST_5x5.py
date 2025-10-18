import torch
from torch import nn

class CNN_MNIST(nn.Module):
    def __init__(self):
        super().__init__()

        self.FeatureExtractor5 = nn.Sequential(
            nn.Conv2d(1, 3, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(3, 16, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, 0),
            nn.MaxPool2d(2),
        )

        self.FeatureExtractor28 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, 1, 0),
            nn.ReLU(),
        )

        self.Clasifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )


    def forward(self, x):
        x = self.FeatureExtractor5(x)
        x = self.FeatureExtractor28(x)      
        x = x.mean(dim=(2, 3))
        x = self.Clasifier(x)
        return x
    
if __name__ == "__main__":
    model = CNN_MNIST()
    
    img = torch.randn(1, 1, 7, 28)
    print(model.FeatureExtractor5(img).shape)

    y = model(img)
    print(y.shape)

    from thop import profile
    flops, params = profile(model, inputs=(img, ))
    print(f"Gflops: {flops / 10**9}, Params: {params}")



