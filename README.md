# AgroVisión

Diagnóstico de cultivos y manejo inteligente del riego. Prototipo del proyecto final de la materia "Fundamentos de IA", hecho en Python con Anaconda.

## Componentes

| Tema | Cuaderno | Qué hace | Modelo guardado |
|---|---|---|---|
| Exploración de datos | `informes/01_eda.ipynb` | Análisis de datos tabulares e imágenes | No aplica |
| Supervisado | `informes/02_supervisado.ipynb` | Compara regresión lineal, Random Forest, Gradient Boosting y KNN sobre el tipo de cultivo | `modelos/supervisado/modelo_supervisado.joblib` |
| No supervisado | `informes/03_no_supervisado.ipynb` | Agrupa parcelas con K-Means y clustering jerárquico; PCA en 2D | `modelos/no_supervisado/modelo_no_supervisado.joblib` |
| CNN | `informes/04_cnn.ipynb` | Clasifica hojas con PyTorch | `informes/checkpoints/best_cnn_plantvillage.pt` |
| Refuerzo | `informes/05_refuerzo.ipynb` | Q-learning para decidir el riego (entorno en `src/parcela_env.py`) | `informes/models/q_table_parcela.npy` |

`informes/04_cnn_GPU.ipynb` es una variante de la CNN para otras tarjetas gráficas (DirectML en AMD/Intel).

## Requisitos

- Anaconda o Miniconda
- Git
- Varios GB libres en disco (el repositorio incluye las imágenes)
- GPU NVIDIA opcional (recomendada para entrenar la CNN)

## Instalación con conda

Ejecuta en Anaconda Prompt (Windows) o en la terminal (macOS/Linux):

```bash
git clone https://github.com/NUINUl/AgroVision.git
cd AgroVision
conda env create -f environment.yml
conda activate proyecto_ia
```

Solo si tienes GPU NVIDIA, instala PyTorch con CUDA:

```bash
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Verifica la instalación:

```bash
python -c "import sklearn, torch, gymnasium, streamlit; print('Entorno listo')"
```

## Ejecución

```bash
jupyter lab
```

Abre la carpeta `informes/` y ejecuta los cuadernos en orden (01 a 05) con **Run > Run All Cells**.

## Estructura del repositorio

```
AgroVision/
├── datasets/          Datos tabulares e imágenes
├── informes/          Cuadernos, gráficas y modelos
├── modelos/           Modelos supervisado y no supervisado
├── src/               Entorno de Gymnasium
├── environment.yml
├── requirements.txt
└── README.md
```

## Conjuntos de datos

### PlantVillage (imágenes)

- Origen: [TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/plant_village)
- Contenido: 54,303 imágenes de hojas sanas y enfermas en 38 categorías. La copia del repositorio tiene 39 carpetas, con y sin aumento de datos.
- Licencia: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

### Crop Recommendation (tabular)

- Origen: [Kaggle, Atharva Ingle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)
- Contenido: 2,200 registros con N, P, K, temperatura, humedad, pH, lluvia y cultivo.
- Licencia: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Nota: el archivo tiene extensión `.xls`, pero es un CSV; se lee con `pd.read_csv`.

## Equipo

| Integrante | Usuario de GitHub | Tema que lidera |
|---|---|---|
| Axel Emiliano Fonseca Morquecho | NUINUl | Aprendizaje supervisado |
| Jorge Alejandro Magaña Hernández | Jorjais7-Al | Aprendizaje no supervisado |
| Luis Joaquín Pérez Muñoz | JaquinPM | Redes neuronales convolucionales (CNN) |
| Jesús Omar Castillo Ríos | Omar-Rios-JC | Aprendizaje por refuerzo |
