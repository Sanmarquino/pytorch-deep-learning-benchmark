# 🧠 Deep Learning Architectures Benchmark: From Perceptrons to Time-Series Forecasting

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sanmarquino/pytorch-deep-learning-benchmark/blob/main/notebooks/01_deep_learning_benchmark.ipynb)

> **¿Cuándo una arquitectura profunda realmente justifica su complejidad?**  
> Este benchmark experimental evalúa 10 mecanismos clave de redes neuronales en **PyTorch** y **Scikit-Learn** —desde la separabilidad lineal y el desvanecimiento de gradientes hasta una comparativa controlada de **MLP vs. CNN 1D vs. LSTM** en pronóstico de series temporales— priorizando evidencia empírica, reproducibilidad y control estricto contra *data leakage*.

---

## 🚀 Hallazgos Ejecutivos

1. **Un MLP liviano superó a LSTM y CNN 1D en pronóstico con ventanas fijas ($k=30$):**  
   Bajo protocolo común (MSE, Adam, partición cronológica 70/15/15), un MLP de **1,537 parámetros** redujo el error absoluto (MAE) en **50.25%** frente a la persistencia (`5.41` vs. `10.87`), entrenando **>3× más rápido** que el LSTM (`1.87 s` vs. `5.84 s`, `MAE = 7.21`, 4,513 parámetros) y acercándose al límite irreducible de ruido de la serie ($\sigma = 6$).
2. **Parsimonia sobre sobreparametrización en fronteras no lineales:**  
   En *two moons*, un MLP regularizado de **33 parámetros** `(8,) | α=0.1` alcanzó el mejor desempeño en prueba (`F1_Test = 0.9087`, brecha `+0.0194`), derrotando a una red de **2,817 parámetros** que memorizó el entrenamiento (`F1_Train = 1.0000`, `F1_Test = 0.8734`, brecha `+0.1266`).
3. **Auditoría programática de cero fuga temporal (*Zero Data Leakage*):**  
   Escalar con estadísticos globales contaminaría el modelo con el *distribution shift* futuro ($\mu_{\text{global}} = 140.01$ vs. $\mu_{\text{train}} = 133.96$). Cada ventana fue validada con aserciones cronológicas (`t_input <= t_target - 1`).
4. **Ablación estable y reproducible:**  
   Ampliar la ventana de $k=7$ a $k=30$ días capturó simultáneamente la estacionalidad semanal y mensual sin solapamiento entre corridas y con coeficientes de variación inferiores al **4%** entre semillas (`CV = 3.93%` en $k=30$).

---

## 📊 Benchmark Principal: Pronóstico de Series Temporales ($k = 30$)

Evaluación en unidades originales sobre el bloque de prueba cronológico intacto (días `765..899`), restaurando el mejor checkpoint de validación:

| Modelo | Parámetros | Mejor Época (Val) | MAE (Test) | RMSE (Test) | Mejora MAE vs. Baseline | Tiempo (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **🏆 MLP (`30→32→16→1`)** | **1,537** | **17** | **5.41** | **6.93** | **+50.25%** | **1.87 s** |
| LSTM (`h=32`) | 4,513 | 75 | 7.21 | 9.05 | +33.64% | 5.84 s |
| CNN 1D (`k=3` + GAP) | 1,665 | 119 | 8.21 | 10.24 | +24.43% | 4.89 s |
| Persistencia (Baseline) | 0 | — | 10.87 | 13.14 | 0.00% | 0.00 s |

![Pronóstico MLP vs CNN 1D vs LSTM](assets/03_forecasting_mlp_cnn_lstm.png)

> **Por qué ganó el MLP:** Al recibir los 30 rezagos con pesos independientes por posición, pondera directamente rezagos críticos ($t-7$, $t-14$, $t-30$) junto con la tendencia lineal. En cambio, `AdaptiveAvgPool1d(1)` en la CNN 1D promedia el eje temporal y aplana la fase semanal, mientras el LSTM subestima picos extremos ante el desplazamiento de nivel por tendencia.

---

## 🔬 Diagnósticos y Mapa de Experimentos (10 Módulos)

### Bloque I — Separabilidad, Regularización y Dinámica de Gradientes
* **01. Perceptrón desde cero (`AND`, `OR`, `XOR`):** Convergencia exacta en puertas linealmente separables (`Accuracy = 1.0` en épocas 4–6) y ciclo límite en `XOR` (`Accuracy = 0.5`).
* **02. Arquitectura, Regularización L2 y Generalización en MLP:** Comparativa de 6 configuraciones (33 a 2,817 parámetros) con visualización 2D de fronteras de decisión y brechas `Train - Test`.
* **03. Activaciones y *Vanishing Gradients* (PyTorch, 3 semillas):** `Sigmoid` atenúa la norma del gradiente **~28×** hacia la primera capa (`ratio = 0.0354`, `77.6%` de pesos casi nulos), mientras `Tanh` (`0.3471`) y `ReLU` (`0.3281`) preservan el flujo.
* **04. Efecto del *Learning Rate* (Adam, 120 épocas):** Diagnóstico cuantitativo de subajuste (`lr=0.0001`), convergencia incompleta (`lr=0.01`) y punto óptimo de *early stopping* (`lr=0.1`, mínimo en época 63, `F1_Test = 0.9106`).

![Fronteras de decisión MLP y sobreajuste](assets/01_mlp_decision_boundaries.png)

![Diagnóstico de desvanecimiento de gradientes](assets/02_gradient_vanishing_activations.png)

### Bloque II — Ingeniería Secuencial, Memoria y Ablación
* **05. Ventanas deslizantes y auditoría anti-fuga:** Splits cronológicos `70/15/15`, validación por índices (`assert`) y análisis del *distribution shift* por tendencia.
* **06. CNN 1D (`kernel_size=3` vs. `7`):** Compromiso entre campo receptivo local (`5` vs. `13` pasos) y complejidad (`1,665` vs. `3,777` parámetros, `+126.8%`).
* **07. Memoria en RNN manual:** Retención de sensibilidad al estado inicial tras 5 pasos: `0.09%` ($w_h=0.2$), `11.52%` ($w_h=0.8$) y `40.44%` ($w_h=1.2$).
* **08. Dinámica de compuertas LSTM:** Mapa de calor de 9 regímenes de borrado, retención pura, sobreescritura y acumulación ($f, i \in \{0.1, 0.5, 0.9\}$).
* **09. Benchmark MLP vs. CNN 1D vs. LSTM:** Evaluación en unidades originales frente a persistencia.
* **10. Estudio de Ablación y Reproducibilidad:** Ventanas $k \in \{7, 14, 30\}$ en múltiples semillas (`MAE` baja de `7.33 ± 0.23` a `6.75 ± 0.02` y `5.39 ± 0.21`, con mejora media de `+50.43%` en $k=30$).

![Ablación por tamaño de ventana y reproducibilidad](assets/04_window_ablation_reproducibility.png)

---

## 🗂️ Estructura del Repositorio

```text
pytorch-deep-learning-benchmark/
├── README.md                                     # Resumen ejecutivo y hallazgos visuales
├── notebooks/
│   └── 01_deep_learning_benchmark.ipynb          # Notebook completo reproducible (Colab / Jupyter)
├── reports/
│   └── reporte_tecnico_deep_learning.pdf         # Informe técnico completo (57 páginas)
├── assets/                                       # Gráficos clave exportados en alta resolución
│   ├── 01_mlp_decision_boundaries.png
│   ├── 02_gradient_vanishing_activations.png
│   ├── 03_forecasting_mlp_cnn_lstm.png
│   └── 04_window_ablation_reproducibility.png
├── requirements.txt
└── .gitignore