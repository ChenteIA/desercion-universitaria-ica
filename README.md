<div align="center">

# Predicción del riesgo de deserción universitaria en la región Ica

**Repositorio de la tesis de licenciatura**

*Predicción del riesgo de deserción universitaria mediante Random Forest y datos socioeconómicos de la Encuesta Nacional de Hogares en la región Ica, 2024*

Universidad Nacional "San Luis Gonzaga" · Facultad de Ciencias · Ica, Perú · 2026

[![Tesis](https://img.shields.io/badge/tesis-UNICA%20·%20Licenciatura-8B0000.svg)](#sobre-la-tesis)
[![Python](https://img.shields.io/badge/python-3.12%2B-3776AB.svg)](requirements.txt)
[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChenteIA/desercion-universitaria-ica/blob/main/reproducir_en_colab.ipynb)
[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)](LICENSE)

</div>

---

Este repositorio contiene el **código fuente completo de mi tesis** para optar el título profesional de Licenciado en Matemática e Informática. Aquí está todo lo necesario para reproducir los resultados que se reportan en el informe final: la preparación de los datos, el entrenamiento y la evaluación de los modelos, y los análisis complementarios. Se cita en el Anexo F del informe.

| | |
|---|---|
| **Autor** | Vicente Jesús Enrique Celis Arias |
| **Universidad** | Universidad Nacional "San Luis Gonzaga" (UNICA), Ica, Perú |
| **Facultad** | Facultad de Ciencias |
| **Título profesional** | Licenciado en Matemática e Informática |
| **Línea de investigación** | Ciencias naturales, ingeniería y tecnologías sostenibles |
| **Fuente de datos** | Encuesta Nacional de Hogares (ENAHO) 2024, INEI |
| **Año** | 2026 |

## Sobre la tesis

**Pregunta de investigación:** ¿en qué medida un modelo *Random Forest* basado en datos socioeconómicos de la Encuesta Nacional de Hogares permite predecir el riesgo de deserción universitaria en la región Ica durante el año 2024?

**Qué se hizo:** se entrenó un modelo *Random Forest* con datos de alcance nacional de la ENAHO 2024 y se validó en la región Ica, que quedó excluida de todo el ajuste. El modelo se comparó con una regresión logística y con XGBoost, se calibró el umbral de decisión para priorizar la sensibilidad, se examinó la equidad entre subgrupos y se explicaron las predicciones con valores SHAP.

- **Población:** personas de 17 a 29 años con estudios universitarios sin concluir (3,523 registros; 888 casos de deserción, 42 de ellos en Ica).
- **Diseño:** cuantitativo, aplicado, de nivel predictivo, no experimental y transversal.

**Resultados en la validación externa (región Ica):**

| Modelo | AUC-ROC (IC 95 %) | AUC-PR |
|---|---|---:|
| ***Random Forest*** | **0.716 (0.624–0.802)** | **0.528** |
| XGBoost | 0.699 (0.602–0.797) | 0.460 |
| Regresión logística | 0.663 (0.557–0.768) | 0.485 |

- El *Random Forest* obtuvo el mejor desempeño, pero quedó por debajo del criterio de 0.80 fijado en la hipótesis general.
- La edad, el estado civil, la posición de parentesco en el hogar y el ingreso per cápita figuraron entre los predictores de mayor contribución.
- **Conclusión:** las variables socioeconómicas de la ENAHO permiten predecir la deserción en Ica solo de manera parcial. Previsiblemente, para mejorar el desempeño habría que incorporar variables académicas.

## Estructura

```
src/                             tubería principal, un módulo por fase
  consolidar.py                  integra los módulos de la ENAHO y construye la variable objetivo
  seleccionar.py                 selección de variables
  entrenar.py                    entrenamiento, búsqueda de hiperparámetros y calibración del umbral
  evaluar.py                     métricas, intervalos de confianza y equidad
  interpretar.py                 valores SHAP globales e individuales
  sensibilidad.py                réplica con una definición alternativa de la clase negativa
analisis/                        análisis complementarios del informe
  salidas/                       resultados agregados en JSON
tests/                           pruebas automatizadas de cada módulo
datos/
  README.md                      cómo obtener los microdatos (no se redistribuyen)
  procesados/
    variables_seleccionadas.json variables candidatas y seleccionadas
requirements.txt                 versiones exactas de las bibliotecas
reproducir_en_colab.ipynb        ejecución completa en Google Colab
```

## Cómo reproducir

### En Google Colab (sin instalar nada)

La forma más sencilla es el cuaderno [`reproducir_en_colab.ipynb`](reproducir_en_colab.ipynb): pulse el botón **Open in Colab** de arriba y ejecute las celdas en orden. El cuaderno descarga por sí mismo los microdatos de la ENAHO 2024 desde el portal oficial del INEI, de modo que no hace falta bajarlos ni subirlos a mano. Funciona con la versión gratuita de Colab, sin GPU, y puede guardar los resultados en su Google Drive.

### En una computadora propia

1. Instalar las dependencias (Python 3.12 o superior):

   ```
   pip install -r requirements.txt
   ```

2. Descargar los microdatos de la ENAHO 2024 y ubicarlos como indica [`datos/README.md`](datos/README.md).

3. Ejecutar la tubería, en este orden, desde la raíz del repositorio:

   ```
   python src/consolidar.py
   python src/seleccionar.py
   python src/entrenar.py
   python src/evaluar.py
   python src/interpretar.py
   python src/sensibilidad.py
   ```

   Los modelos se guardan en `modelos/` y las tablas y figuras en `resultados/`. Ambas carpetas se generan localmente y no se versionan.

4. Los análisis complementarios se ejecutan de forma independiente, una vez entrenados los modelos. Por ejemplo:

   ```
   python analisis/ic_auc_subgrupos.py
   python analisis/recalibracion_rf.py
   ```

Las pruebas no requieren los microdatos:

```
pytest
```

Todos los procedimientos aleatorios usan la semilla 42.

## Datos

Los microdatos pertenecen al Instituto Nacional de Estadística e Informática (INEI) y son de acceso público y gratuito. Este repositorio no los incluye, ni incluye los modelos entrenados ni registros individuales de personas encuestadas; solo contiene código y resultados agregados.

## Cómo citar

Si usa este código, cite la tesis:

> Celis Arias, V. J. E. (2026). *Predicción del riesgo de deserción universitaria mediante Random Forest y datos socioeconómicos de la Encuesta Nacional de Hogares en la región Ica, 2024* [Tesis de licenciatura, Universidad Nacional San Luis Gonzaga]. Código disponible en https://github.com/ChenteIA/desercion-universitaria-ica

## Licencia

El código se distribuye bajo la licencia MIT (véase [`LICENSE`](LICENSE)). La licencia cubre únicamente el código de este repositorio; los microdatos de la ENAHO se rigen por las condiciones de uso del INEI.

## Advertencia de uso

El puntaje que produce el modelo es un instrumento de priorización del apoyo institucional. No debe emplearse para sancionar, estigmatizar ni restringir servicios a ninguna persona. El modelo identifica perfiles asociados a una deserción ya ocurrida, con datos transversales; su uso como sistema de alerta temprana requeriría una validación previa con datos longitudinales.
