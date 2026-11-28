import pandas as pd
import numpy as np
import torch
import os
import pickle
import torch.nn as nn
from copy import deepcopy
from torchao.quantization import (
    quantize_,
    Int8DynamicActivationInt8WeightConfig
)
from torch.utils.data import DataLoader


class Teacher(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden_size: int = 256):
        super(Teacher, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size*2, hidden_size*4),
            nn.ReLU(),
            nn.Linear(hidden_size*4, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size*2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_classes)
        )

    def forward(self, x):
        return self.network(x)


class Student(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden_size: int = 256):
        super(Student, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(n_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_classes)
        )

    def forward(self, x):
        return self.network(x)


def get_model_size(model: nn.Module):
    size = 0
    for param in model.parameters():
        if hasattr(param, "qdata"):
            size += param.qdata.numel() * param.qdata.element_size()
            size += param.scale.numel() * param.scale.element_size()
        else:
            size += param.numel() * param.element_size()

    for buffer in model.buffers():
        size += buffer.numel() * buffer.element_size()

    return size

def quantize_model(model: nn.Module):
    quantized_model = deepcopy(model).cpu().eval()

    quantize_(
        quantized_model,
        Int8DynamicActivationInt8WeightConfig()
    )

    return quantized_model

def test(model: nn.Module, test_loader: DataLoader):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:

            outputs = model(inputs)
            predicted = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy    

def train(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,  epochs: int,
          learning_rate: float):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=epochs * len(train_loader),
        eta_min=1e-5
    )

    best_acc = 0.0
    patience = 3
    not_improved = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            # inputs: A collection of batch_size images
            # labels: A vector of dimensionality batch_size with integers denoting class of each image
            optimizer.zero_grad()
            outputs = model(inputs)

            # outputs: Output of the network for the collection of images. A tensor of dimensionality batch_size x num_classes
            # labels: The actual labels of the images. Vector of dimensionality batch_size
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader)}")

        if epoch % 10 == 0:
            val_acc = test(model, val_loader)
            if val_acc > best_acc:
                best_acc = val_acc
                best_model = deepcopy(model.state_dict())
                not_improved = 0
            else:
                not_improved += 1

            if not_improved >= patience:
                break
        
    return best_model

def knowledge_dist_train(teacher: nn.Module, student: nn.Module, train_loader: DataLoader, 
                         val_loader: DataLoader, epochs: int, learning_rate: float, T: int,
                         soft_target_loss_weight: float, ce_loss_weight: float):
    ce_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(student.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=epochs * len(train_loader),
        eta_min=1e-5
    )

    teacher.eval()
    best_acc = 0.0
    patience = 3
    not_improved = 0

    for epoch in range(epochs):
        student.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            # inputs: A collection of batch_size images
            # labels: A vector of dimensionality batch_size with integers denoting class of each image
            optimizer.zero_grad()

            with torch.no_grad():
                teacher_logits = teacher(inputs)

            student_logits = student(inputs)

            soft_targets = nn.functional.softmax(teacher_logits / T, dim=-1)
            soft_prob = nn.functional.log_softmax(student_logits / T, dim=-1)

            soft_targets_loss = torch.sum(soft_targets * (soft_targets.log() - soft_prob)) / soft_prob.size()[0] * (T**2)

            label_loss = ce_loss(student_logits, labels)
            loss = soft_target_loss_weight * soft_targets_loss + ce_loss_weight * label_loss

            loss.backward()
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader)}")

        if epoch % 10 == 0:
            val_acc = test(student, val_loader)
            if val_acc > best_acc:
                best_acc = val_acc
                best_model = deepcopy(student.state_dict())
                not_improved = 0
            else:
                not_improved += 1

            if not_improved >= patience:
                break
    return best_model

def main(data_path: str, batch_size: int = 128):

    abs_data_path = os.path.abspath(data_path)

    with (open(os.path.join(abs_data_path, "train.pkl"), "rb") as f,
          open(os.path.join(abs_data_path, "validation.pkl"), "rb") as vf,
          open(os.path.join(abs_data_path, "test.pkl"), "rb") as tf):
        
        train_data = pickle.load(f)
        val_data = pickle.load(vf)
        test_data = pickle.load(tf)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=True)

    torch.manual_seed(42)
    teacher = Teacher(len(train_data.features), len(train_data.label_map.keys()), hidden_size=256)
    best_model = train(teacher, train_loader, val_loader, epochs=200, learning_rate=0.001)
    teacher.load_state_dict(best_model)
    teacher_acc = test(teacher, test_loader)

    student = Student(len(train_data.features), len(train_data.label_map.keys()), hidden_size=16)
    best_model = train(student, train_loader, val_loader, epochs=200, learning_rate=0.001)
    student.load_state_dict(best_model)
    student_acc = test(student, test_loader)

    student_kd = Student(len(train_data.features), len(train_data.label_map.keys()), hidden_size=16)
    best_model = knowledge_dist_train(teacher, student_kd, train_loader, val_loader, epochs=200, learning_rate=0.001,
                                      T=3, soft_target_loss_weight=0.1, ce_loss_weight=0.9)
    student.load_state_dict(best_model)
    student_kd_acc = test(student_kd, test_loader)

    # quant_student = quantize_model(student)
    # student_acc2 = test(quant_student, test_loader)

    print(f"Teacher accuracy: {teacher_acc:.2f}%")
    print(f"Student accuracy without KD: {student_acc:.2f}%")
    print(f"KD student accuracy: {student_kd_acc:.2f}%")
    # print(f"Quantized student accuracy: {student_acc2:.2f}%")

    teach_size = get_model_size(teacher)
    student_size = get_model_size(student_kd)
    # quant_s_size = get_model_size(quant_student)

    print(f"Teacher size: {teach_size/1024**2:.2f} MiB")
    print(f"Student size: {student_size/1024:.2f} KiB")
    # print(f"Quantized student size: {quant_s_size:.2f} B")

    # torch.save(quant_student.state_dict(), "models/quant_student.pt")

if __name__ == "__main__":
    main("data/")