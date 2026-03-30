import torch
import torch.nn as nn
# dropout_layer = nn.Dropout(p=0.5)
# t1 = torch.Tensor([1,2,3])
# t2 = dropout_layer(t1)
# print(t2)


# layer = nn.Linear(in_features=3, out_features=5, bias=True)
# #线性变化,乘以一个矩阵加上一个偏执
# t1 = torch.Tensor([1,2,3])
# t2 = torch.Tensor([[1,2,3]])
# output2 = layer(t2)
# print(output2)

# t = torch.tensor([[1,2,3,4,5,6],[7,8,9,10,11,12]])#[2,6]
# t_view1 = t.view(3,4)
# print(t_view1)
# t_view2 = t.view(6,2)
# print(t_view2)

# t1 = torch.Tensor([[[1,2,3],[4,5,6]]])#[1,2,3]
# t1 = t1.transpose(2,0)
# print(t1)

# t1 = torch.Tensor([[1,2,3],[4,5,6],[7,8,9]])
# print(torch.triu(t1,diagonal=0))

x= torch.arange(1,7)
y = torch.reshape(x,(2,3))
print(y)
z=torch.reshape(x,(3,-1))
print(z)