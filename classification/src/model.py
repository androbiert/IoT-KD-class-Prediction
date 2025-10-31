import torch
import torch.nn as nn

class TeacherNet(nn.Module):
    """
    Deep Neural Network acting as the Teacher model for IoT attack classification.
    High capacity model with multiple hidden layers and dropout for regularization.
    """
    def __init__(self, input_dim: int, num_classes: int = 2):
        super(TeacherNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)



class StudentNet(nn.Module):
    """
    Lightweight neural network for Knowledge Distillation.
    Smaller architecture designed to mimic Teacher outputs efficiently.
    """
    def __init__(self, input_dim: int, num_classes: int = 2):
        super(StudentNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    
    input_dim = 20
    num_classes = 2

    print("Creating Teacher and Student models with input_dim=", input_dim)
    teacher = TeacherNet(input_dim=input_dim, num_classes=num_classes)
    student = StudentNet(input_dim=input_dim, num_classes=num_classes)

    print(f"Teacher params: {count_parameters(teacher):,}")
    print(f"Student params: {count_parameters(student):,}")


    x = torch.randn(4, input_dim)
    out_t = teacher(x)
    out_s = student(x)

    print("Teacher output shape:", out_t.shape)
    print("Student output shape:", out_s.shape)


# Creating Teacher and Student models with input_dim= 20
# Teacher params: 47,554
# Student params: 1,474
# Teacher output shape: torch.Size([4, 2])
# Student output shape: torch.Size([4, 2])