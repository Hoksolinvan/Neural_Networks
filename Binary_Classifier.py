from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from torch import nn
n_samples = 1000

X, y = make_circles(n_samples, noise=0.03, random_state=42)

device = "cuda" if torch.cuda.is_available() else "cpu"

X = torch.from_numpy(X).type(torch.float)
y = torch.from_numpy(y).type(torch.float)


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)


class BinaryClassifier(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.neural_network = nn.Sequential(
        nn.Linear(in_features=2,out_features=8),
        nn.ReLU(),
        nn.Linear(in_features=8,out_features=8),
        nn.ReLU(),
        nn.Linear(in_features=8,out_features=1)
        
    )
  
  def forward(self,x):
    return self.neural_network(x)


classifier = BinaryClassifier().to(device)

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(classifier.parameters(),lr=1)


epochs = 1_000

X_train = X_train.to(device)
y_train = y_train.to(device)
X_test = X_test.to(device)
y_test = y_test.to(device)


for epoch in range(epochs):

  classifier.train()
  y_logits = classifier(X_train).squeeze()
  y_pred = torch.round(torch.sigmoid(y_logits))

  loss = loss_fn(y_logits,y_train)
  
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()

  classifier.eval()

  with torch.inference_mode():
    test_logits = classifier(X_test).squeeze()
    test_pred = torch.round(torch.sigmoid(test_logits))

    test_loss = loss_fn(test_logits,y_test)


    if epoch % 10 == 0:
      print(f"Epoch: {epoch} | Loss: {loss} | Test Loss: {test_loss}")


