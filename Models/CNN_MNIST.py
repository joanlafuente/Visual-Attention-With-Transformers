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
    
    def load_state_dict(self, state_dict, strict = True, assign = False):
        # Keep the current weights of the classifier and feature extractor28
        tmp_dict = self.state_dict()
        keys2remove = []
        print("Custom load state")
        for key in state_dict:
            if ("FeatureExtractor28" in key or "Clasifier" in key) and key in tmp_dict:
                print("Keeping key:", key)
                state_dict[key] = tmp_dict[key]
            elif key not in tmp_dict:
                keys2remove.append(key)

        for key in keys2remove:
            print("Removing key:", key)
            del state_dict[key]
            
        return super().load_state_dict(state_dict, strict, assign)
    

if __name__ == "__main__":
    model = CNN_MNIST()
    
    img = torch.randn(1, 1, 28, 28)
    y = model(img)
    print(y.shape)

    from thop import profile
    flops, params = profile(model, inputs=(img, ))
    print(f"Gflops: {flops / 10**9}, Params: {params}")



