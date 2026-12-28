import torch
from torch import nn
import matplotlib.pyplot as plt

torch.__version__ 

device = "cuda" if torch.cuda.is_available() else "cpu"

weights = 0.7
bias = 0.3

start = 0
end = 0.1
steps = 0.02

X = torch.arange(start,end,step=steps).unsqueeze(dim=1)
y = weights * X + bias
X[:10], y[:10]

train_split = int(0.8*len(X))
X_train_split, y_train_split = X[:train_split], y[:train_split]
X_test_split, y_test_split = X[train_split:], y[train_split:]
len(X_train_split), len(y_train_split), len(X_test_split), len(y_test_split)



class LinearRegressionModel(torch.nn.Module):
  def __init__(self):
    super().__init__()
    # self.weights = torch.nn.Parameter(torch.randn(1,dtype=torch.float),requires_grad=True)
    # self.bias = torch.nn.Parameter(torch.randn(1,dtype=torch.float),requires_grad=True)
    self.linear_layer = nn.Linear(in_features=1,out_features=1)
   

  def forward(self, X:torch.Tensor):
    return self.linear_layer(X)



torch.manual_seed(42)

model = LinearRegressionModel()
model.to(device)
next(model.parameters()).device


loss_fn = torch.nn.L1Loss()
optimizer = torch.optim.SGD(params=model.parameters(),lr=0.01)

epochs = 1000
X_train_split = X_train_split.to(device)
y_train_split = y_train_split.to(device)
X_test_split = X_test_split.to(device)
y_test_split = y_test_split.to(device)


for epoch in range(epochs):
  model.train()
  y_pred = model(X_train_split)
  loss = loss_fn(y_pred,Y_train_split)
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()

  model.eval()

  with torch.inference_mode():
    test_pred = model(X_test_split)
    test_loss = loss_fn(test_pred,y_test_split)

  
  if epoch % 100 == 0:
    print(f"Epoch: {epoch} | MAE Train Loss: {loss} | MAE Test Loss: {test_loss} ")
