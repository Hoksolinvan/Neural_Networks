
import torch

from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"


class MultiClassBinaryClassifier(torch.nn.Module):
  def __init__(self,input_features,output_features,hidden_units):
    super().__init__()
    self.linear_layer_stack = nn.Sequential(
        nn.Linear(in_features=input_features,out_features=hidden_units),
        #nn.ReLU()
        nn.Linear(in_features=hidden_units,out_features=hidden_units),
        #nn.ReLU()
        nn.Linear(in_features=hidden_units,out_features=output_features)
    )

  def forward(self,x):
    return self.linear_layer_stack(x)
    





Classifier = MultiClassBinaryClassifier(input_features=2,output_features=4,hidden_units=8).to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params=Classifier.parameters(),lr=0.1)


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    test_size=0.2,
                                                    random_state=42)


#Classifier(X_train.to(device))[:5]


torch.manual_seed(42)

epochs = 100

X_train, Y_train = X_train.to(device), y_train.to(device) 
X_test,y_test = X_test.to(device), y_test.to(device)

for epoch in range(epochs):
  Classifier.train()
  y_logits = Classifier(X_train).squeeze()
  y_pred = torch.softmax(y_logits,dim=1).argmax(dim=1)

  loss = loss_fn(y_logits,y_train)
  acc = accuracy_fn(y_true=y_train,y_pred=y_pred)

  optimizer.zero_grad()
  loss.backward()
  optimizer.step()


  Classifier.eval()
  with torch.inference_mode():
    test_logits = Classifier(X_test).squeeze()
    test_pred = torch.softmax(test_logits,dim=1).argmax(dim=1)

    test_loss = loss_fn(test_logits,y_test)
    test_acc = accuracy_fn(y_true=y_test, y_pred=test_pred)
  
  if epoch % 10 == 0:
    print(f"Epoch: {epoch} | Loss: {loss} | Accuracy: {acc} | Test Loss: {test_loss} | Test Accuracy: {test_acc}")
    
  
  
