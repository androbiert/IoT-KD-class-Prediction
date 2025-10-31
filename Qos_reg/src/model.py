import torch
import torch.nn as nn
import torch.nn.functional as F



class TeacherNet(nn.Module):
    """
    Improved Teacher Network for QoS Regression
    - Larger capacity: 512 → 256 → 128 → 64 → 32 → 1
    - LeakyReLU to prevent dying neurons
    - Reduced dropout for better learning
    - BatchNorm for stable training
    """
    def __init__(self, input_dim, dropout=0.3):
        super(TeacherNet, self).__init__()

        self.model = nn.Sequential(
            # Layer 1: input → 512
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            # Layer 2: 512 → 256
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            # Layer 3: 256 → 128
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout * 0.67),  # 0.2 if dropout=0.3

            # Layer 4: 128 → 64
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout * 0.67),

            # Layer 5: 64 → 32
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),

            # Output layer: 32 → 1
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.model(x)


class StudentNet(nn.Module):
    """
    Improved Student Network for QoS Regression
    - Increased capacity: 64 → 32 → 16 → 1 (was 32 → 16 → 8 → 1)
    - LeakyReLU activation
    - BatchNorm for stability
    """
    def __init__(self, input_dim):
        super(StudentNet, self).__init__()

        # Improved architecture
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        
        self.fc3 = nn.Linear(32, 16)
        self.bn3 = nn.BatchNorm1d(16)
        
        self.out = nn.Linear(16, 1)

    def forward(self, x):
        x = F.leaky_relu(self.bn1(self.fc1(x)), 0.1)
        x = F.leaky_relu(self.bn2(self.fc2(x)), 0.1)
        x = F.leaky_relu(self.bn3(self.fc3(x)), 0.1)
        return self.out(x)


if __name__ == "__main__":
    # Test the models
    x = torch.randn(128, 50)  # Batch of 128 samples with 50 features
    teacher = TeacherNet(input_dim=50)
    student = StudentNet(input_dim=50)

    # Forward pass
    teacher_out = teacher(x)
    student_out = student(x)

    # Count parameters
    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student.parameters())

    print(f" Teacher Network:")
    print(f"   Parameters: {teacher_params:,}")
    print(f"   Output shape: {teacher_out.shape}")
    
    print(f"\n Student Network:")
    print(f"   Parameters: {student_params:,}")
    print(f"   Output shape: {student_out.shape}")
    
    print(f"\n Compression ratio: {student_params/teacher_params:.2%}")
