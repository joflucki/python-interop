import torch
import tensor_add

# Create two example tensors on GPU
a = torch.tensor([1.0, 2.0, 3.0], device='cuda')
b = torch.tensor([4.0, 5.0, 6.0], device='cuda')

# Add the tensors using the CUDA function
result = tensor_add.tensor_add(a, b)
print(result)  # Output: tensor([5., 7., 9.], device='cuda:0')


# TODO: update to match other use.py files in the project