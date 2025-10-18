from e2cnn import gspaces, nn as e2nn
import torch.nn as nn

class DihedralGCNN(nn.Module):
    def __init__(self, n_classes=10, N=8):
        super().__init__()
        self.r2_act = gspaces.FlipRot2dOnR2(N)  # D_N group
        in_type = e2nn.FieldType(self.r2_act, [self.r2_act.trivial_repr])
        self.input_layer = e2nn.R2Conv(in_type, e2nn.FieldType(self.r2_act, 8*[self.r2_act.regular_repr]),
                                       kernel_size=5, padding=2)
        self.relu = e2nn.ReLU(self.input_layer.out_type, inplace=True)
        self.pool = e2nn.PointwiseMaxPool(self.input_layer.out_type, 2)
        self.gpool = e2nn.GroupPooling(self.pool.out_type)
        self.fc = nn.Linear(self.gpool.out_type.size*14*14, n_classes)

    def forward(self, x):
        x = e2nn.GeometricTensor(x, self.input_layer.in_type)
        x = self.relu(self.input_layer(x))
        x = self.pool(x)
        x = self.gpool(x)
        x = x.tensor.view(x.tensor.size(0), -1)
        return self.fc(x)