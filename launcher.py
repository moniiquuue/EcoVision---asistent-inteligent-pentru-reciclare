import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
import os

# --- Funcții pentru butoane ---
def run_train():
    """Rulează train_model.py"""
    try:
        subprocess.run([sys.executable, "train_model.py"], check=True)
    except subprocess.CalledProcessError as e:
        messagebox.showerror("Eroare", f"Train model a eșuat:\n{e}")

def run_app():
    """Rulează app_webcam.py"""
    try:
        subprocess.run([sys.executable, "app_webcam.py"], check=True)
    except subprocess.CalledProcessError as e:
        messagebox.showerror("Eroare", f"App Webcam a eșuat:\n{e}")

def exit_app():
    root.destroy()

# --- Fereastra principală ---
root = tk.Tk()
root.title("EcoVision Launcher")
root.geometry("300x200")

label = tk.Label(root, text="EcoVision", font=("Helvetica", 14))
label.pack(pady=20)

btn_train = tk.Button(root, text="Generate Model and Labels", width=30, command=run_train)
btn_train.pack(pady=5)

btn_app = tk.Button(root, text="Run App", width=30, command=run_app)
btn_app.pack(pady=5)

btn_exit = tk.Button(root, text="Exit", width=30, command=exit_app)
btn_exit.pack(pady=5)

root.mainloop()
