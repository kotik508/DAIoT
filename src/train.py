import torch
import optuna
import os
import pickle
import argparse
import torch.nn as nn
from optuna.samplers import TPESampler
from functools import partial
from copy import deepcopy
from torch.utils.data import DataLoader


parser = argparse.ArgumentParser()
parser.add_argument("--data_path", type=str, help="Path to data folder containing train.pkl, validation.pkl, test.pkl")
parser.add_argument("--teacher_path", type=str, default=None, help="Path to teacher model to bypass training.")
parser.add_argument("--batch_size", type=int, default=128, help="Batch size for loading data.")
parser.add_argument("--hidden_size_student", type=int, default=8, help="Size of student's hidden layer.")
parser.add_argument("--hidden_size_teacher", type=int, default=256, help="Size of teacher's hidden layer.")
parser.add_argument("--optimize", action="store_true", help="Whether optuna optimization for knowledge distillation should run")
parser.add_argument("--optuna_study_name", type=str, default=None, help="Optuna study name to load or save.")
parser.add_argument("--seed", type=int, default=42, help="Random seed")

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
    def __init__(self, n_features: int, n_classes: int, hidden_size: int = 8):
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

        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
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
                         soft_target_loss_weight: float, ce_loss_weight: float, verbose: bool = True):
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

        if verbose:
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

def obj_func(trial: optuna.Trial, teacher: nn.Module, student: nn.Module,
             train_loader: DataLoader, val_loader: DataLoader):
    """
    Objective function for optuna study
    Args:
        trial: The optuna.Trial object for suggesting values.
        teacher: The teacher model used in KD.
        student: The student model used in KD.
        train_loader: The torch.utils.data.DataLoader object with training data.
        val_loader: The torch.utils.data.DataLoader object with validation data.
    """

    soft_target_loss_weight = trial.suggest_float("soft_target_loss_weight", 0.05, 0.95)
    params = {
        "teacher": teacher,
        "student": deepcopy(student),
        "train_loader": train_loader,
        "val_loader": val_loader,
        "epochs": trial.suggest_int("epochs", 100, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.0001, 0.01),
        "T": trial.suggest_int("T", 1, 10),
        "soft_target_loss_weight": soft_target_loss_weight,
        "ce_loss_weight": 1 - soft_target_loss_weight,
        "verbose": False
    }

    best_model = knowledge_dist_train(**params)
    student.load_state_dict(best_model)
    return test(student, test_loader=val_loader)

def run_study(study_name: str, storage: str, objective_func: callable, 
              seed: int, n_trials: int) -> optuna.study.Study:
    if study_name in optuna.get_all_study_names(storage=storage):
        optuna.delete_study(study_name=study_name, storage=storage)

    study = optuna.create_study(
        sampler=TPESampler(seed=seed),
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize"
    )
    study.optimize(objective_func, n_trials, show_progress_bar=True)

    return study

def create_cpp_impl(model: nn.Module):

    path = os.path.relpath(os.path.join(os.path.dirname(__file__), "../wokwi/include/model_weights.h"))
    with open(path, "w") as f:
        f.write("#pragma once\n\n")
        f.write("#include <array>\n\n")

        for name, tensor in model.state_dict().items():
            name = name.replace(".", "_")
            values = tensor.detach().cpu().numpy()

            if values.ndim == 1:
                n = values.shape[0]
                vals = ", ".join(f"{v:.9e}f" for v in values)

                f.write(
                    f"constexpr std::array<float, {n}> "
                    f"{name} = {{{vals}}};\n\n"
                )

            elif values.ndim == 2:
                rows, cols = values.shape

                f.write(
                    f"constexpr std::array<std::array<float, {cols}>, {rows}> "
                    f"{name} = {{{{\n"
                )

                for row in values:
                    vals = ", ".join(f"{v:.9e}f" for v in row)
                    f.write(f"    {{{vals}}},\n")

                f.write("}};\n\n")

def main(data_path: str, teacher_path: str | None = None, batch_size: int = 128,
         hidden_size_student: int = 8, hidden_size_teacher: int = 256, optimize: bool = False, 
         optuna_study_name: str | None = None, seed: int = 42):

    # Load datasets
    with (open(os.path.join(data_path, "train.pkl"), "rb") as f,
          open(os.path.join(data_path, "validation.pkl"), "rb") as vf,
          open(os.path.join(data_path, "test.pkl"), "rb") as tf):
        
        train_data = pickle.load(f)
        val_data = pickle.load(vf)
        test_data = pickle.load(tf)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size,shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    # Initialize teacher by either training or loading
    torch.manual_seed(seed)
    teacher = Teacher(len(train_data.features), len(train_data.label_map.keys()), hidden_size=hidden_size_teacher)
    if teacher_path is None:
        best_model = train(teacher, train_loader, val_loader, epochs=200, learning_rate=0.001)
        teacher.load_state_dict(best_model)
    else:
        teacher.load_state_dict(torch.load(teacher_path))
    teacher_acc = test(teacher, test_loader)

    # Initialize student
    student = Student(len(train_data.features), len(train_data.label_map.keys()), hidden_size=hidden_size_student)
    student_kd = deepcopy(student)

    """
    Optuna study for obtaining best knowledge distillation parameters
    """
    storage_path = os.path.relpath(os.path.join(os.path.dirname(__file__), "../data/optuna.sqlite3"))
    storage = os.path.join("sqlite:///", storage_path)
    study_name = optuna_study_name if optuna_study_name is not None else "signal_study"
    if optimize:
        objective = partial(obj_func, teacher=teacher, student=student, train_loader=train_loader,
                            val_loader=val_loader)

        study = run_study(
            study_name=study_name,
            storage=storage,
            objective_func=objective,
            seed=seed,
            n_trials=50
            )
    else:
        study = optuna.load_study(study_name=study_name, storage=storage)

    print(f"Best study parameters: {study.best_params}")
    print(f"Best study result: {study.best_value}")


    # Train basic student
    best_model = train(student, train_loader, val_loader, epochs=200, learning_rate=0.001)
    student.load_state_dict(best_model)
    student_acc = test(student, test_loader)

    # Initialize KD student
    best_model = knowledge_dist_train(teacher=teacher, student=student_kd, train_loader=train_loader,
                                      val_loader=val_loader, ce_loss_weight=1-study.best_params["soft_target_loss_weight"], 
                                      **study.best_params)
    student_kd.load_state_dict(best_model)
    student_kd_acc = test(student_kd, test_loader)
    
    # Print out accuracies and sizes
    print(f"Teacher accuracy: {teacher_acc:.2f}%")
    print(f"Student accuracy without KD: {student_acc:.2f}%")
    print(f"KD student accuracy: {student_kd_acc:.2f}%")

    teach_size = get_model_size(teacher)
    student_size = get_model_size(student_kd)

    print(f"Teacher size: {teach_size/1024**2:.2f} MiB")
    print(f"Student size: {student_size/1024:.2f} KiB")

    create_cpp_impl(student_kd)

    if teacher_path is None:
        teacher_save_path = os.path.relpath(os.path.join(os.path.dirname(__file__), "../models/teacher.pt"))
        torch.save(teacher.state_dict(), teacher_save_path)
    student_save_path = os.path.relpath(os.path.join(os.path.dirname(__file__), "../models/signal_model.pt"))
    torch.save(student_kd.state_dict(), student_save_path)

if __name__ == "__main__":
    main_args = parser.parse_args()
    main(data_path=main_args.data_path, teacher_path=main_args.teacher_path, batch_size=main_args.batch_size,
         hidden_size_student=main_args.hidden_size_student, hidden_size_teacher=main_args.hidden_size_teacher,
         optimize=main_args.optimize, optuna_study_name=main_args.optuna_study_name, seed=main_args.seed)