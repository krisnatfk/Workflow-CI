# Workflow-CI - MSML

Repository ini digunakan untuk Kriteria 3 submission Dicoding Membangun Sistem Machine Learning.

## Struktur

```text
Workflow-CI
├── .github/workflows/main.yml
└── MLProject
    ├── modelling.py
    ├── conda.yaml
    ├── MLProject
    └── breast_cancer_preprocessing
```

## Cara menjalankan lokal

```bash
pip install mlflow==2.19.0 pandas numpy scikit-learn matplotlib
mlflow run MLProject --env-manager=local
```

## Catatan

Workflow GitHub Actions akan menjalankan MLflow Project dan menyimpan hasil `mlruns` sebagai artifact GitHub Actions.
