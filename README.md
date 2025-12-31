# **EcoVision - Asistent Inteligent pentru Reciclare**

## **Descriere**

EcoVision este un sistem care detectează și clasifică deșeuri (Plastic, Hârtie, Sticlă, Metal) folosind Deep Learning și oferă explicații vizuale prin heatmap-uri (LIME).

Proiectul include:

* `train_model.py` → antrenarea CNN-ului și Transfer Learning
* `app_webcam.py` → aplicație real-time cu camera web
* `launcher.py` → fereastra desktop cu butoane pentru Train, Run App și Exit

---

## **Cerințe**

* **Python 3.10** (recomandat pentru compatibilitate)
* Windows (testat pe Windows)
* Virtual Environment (venv) recomandat

> **Notă:** Proiectul a fost dezvoltat și testat cu **Python 3.10** pe Windows.

---

## **Instalare și rulare**

### 1. Crearea și activarea virtual environment

Deschide terminalul și rulează comenzile următoare:

```bash
# Crearea venv
python3.10 -m venv venv

# Activarea venv (Windows)
venv\Scripts\activate

# Instalarea dependențelor
pip install -r requirements.txt
```

---

### 2. Rularea aplicației

#### a) Prin launcher

1. Dublu-click pe `launcher.py` (sau pe fișierul `.bat` creat pentru desktop).
2. Fereastra va avea **trei butoane**:

   * **Generate Model and Labels** → rulează antrenarea modelului și generează `eco_model.h5` și `labels.txt`
   * **Run App** → deschide aplicația webcam în timp real
   * **Exit** → închide launcher-ul

#### b) Direct din terminal

* **Train model:**

```bash
python train_model.py
```

* **Aplicație webcam:**

```bash
python app_webcam.py
```

---

## **Structura proiectului**

```
EcoVision_Proiect/
│
├── dataset/           # Folder cu imagini TrashNet
│   ├── plastic/
│   ├── hartie/
│   ├── sticla/
│   └── metal/
├── lime_heatmaps/  #imagini cu rezultatele obținute
├── plots/
│   ├── comparative_plot.png
├── train_model.py
├── app_webcam.py
├── launcher.py
├── requirements.txt
└── labels.txt (generat după antrenare)
├── README.md
└── eco_model.h5(generat după antrenare)

```

---

## **Observații**

* Asigură-te că folderul `dataset` există și conține subfolderele cu clasele corecte.
* După antrenare, se generează:

  * `eco_model.h5` → modelul salvat
  * `labels.txt` → etichetele claselor
* Heatmap-urile LIME se salvează în folderul `lime_heatmaps/` la apăsarea tastei `s` în aplicația webcam.

---


