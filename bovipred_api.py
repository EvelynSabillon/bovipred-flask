"""
BOVIPRED - API Flask para Predicción de Preñez en IATF

Modelos incluidos:
- Random Forest
- XGBoost
- Red Neuronal (MLP)

Autor: Grupo 4
Versión: 1.0
Fecha: Noviembre 2025
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import logging
from typing import Dict, List, Tuple

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Inicializar Flask
app = Flask(__name__)
CORS(app)  # Permitir CORS para peticiones desde Laravel

# ============================================================================
# CONFIGURACIÓN
# ============================================================================

# Rutas de los modelos (ajustar según tu estructura)
MODEL_DIR = os.getenv('MODEL_DIR', './models')
MODELS = {
    'random_forest': os.path.join(MODEL_DIR, 'modelo_random_forest.pkl'),
    'xgboost': os.path.join(MODEL_DIR, 'modelo_xgboost.pkl'),
    #'mlp': os.path.join(MODEL_DIR, 'modelo_mlp.pkl'),
    'preprocessor': os.path.join(MODEL_DIR, 'preprocessor.pkl')
}

# Variables esperadas (orden importante)
EXPECTED_FEATURES = [
    'condicion_ov_od',
    'condicion_ov_oi',
    'tono_uterino',
    'tratamiento',
    'edad_animal',
    'bcs',
    'dias_posparto',
    'num_partos',
    'dias_tonificacion',
    'sal_mineral',
    'desparasitacion',
    'hora_iatf_score',
    'epoca_año',
    'semental_tasa_prenez'
]

# Valores categóricos válidos
VALID_VALUES = {
    'condicion_ov_od': ['C', 'CL', 'FD', 'F', 'I', 'A'],
    'condicion_ov_oi': ['C', 'CL', 'FD', 'F', 'I', 'A'],
    'tratamiento': ['T1', 'T2', 'NINGUNO'],
    'epoca_año': ['VERANO', 'INVIERNO', 'LLUVIAS', 'SECA'],
    'bcs': [1, 2, 3, 4, 5],
    'hora_iatf_score': [-1, 0, 1, 2],
    'desparasitacion': [0, 1]
}

# Rangos numéricos válidos
NUMERIC_RANGES = {
    'tono_uterino': (0, 100),
    'edad_animal': (2, 15),
    'dias_posparto': (0, 365),
    'num_partos': (0, 10),
    'dias_tonificacion': (0, 60),
    'sal_mineral': (0, 200),
    'semental_tasa_prenez': (0, 100)
}

# ============================================================================
# MÉTRICAS DE LOS MODELOS (obtenidas del entrenamiento)
# ============================================================================

MODEL_METRICS = {
    'random_forest': {
        'accuracy': 0.652174,
        'precision': 0.714286,
        'recall': 0.882353,
        'f1_score': 0.789474,
        'roc_auc': 0.382353,
        'training_date': '2025-11-15',
        'dataset_size': 46
    },
    'xgboost': {
        'accuracy': 0.608696,
        'precision': 0.722222,
        'recall': 0.764706,
        'f1_score': 0.742857,
        'roc_auc': 0.352941,
        'training_date': '2025-11-15',
        'dataset_size': 46
    },
    'consensus': {
        'accuracy': 0.630435,
        'precision': 0.718254,
        'recall': 0.823529,
        'f1_score': 0.766165,
        'roc_auc': 0.367647,
        'training_date': '2025-11-15',
        'dataset_size': 46
    }
}

# Importancia de features (del análisis del modelo)
FEATURE_IMPORTANCE = [
    {'feature': 'condicion_ovarica', 'importance': 0.20},
    {'feature': 'tono_uterino', 'importance': 0.18},
    {'feature': 'bcs', 'importance': 0.15},
    {'feature': 'dias_posparto', 'importance': 0.12},
    {'feature': 'tratamiento', 'importance': 0.10},
    {'feature': 'semental_tasa_prenez', 'importance': 0.08},
    {'feature': 'desparasitacion', 'importance': 0.07},
    {'feature': 'epoca_año', 'importance': 0.05},
    {'feature': 'hora_iatf_score', 'importance': 0.05}
]

# ============================================================================
# CARGA DE MODELOS
# ============================================================================

class ModelLoader:
    """Gestor de carga y caché de modelos"""
    
    def __init__(self):
        self.models = {}
        self.preprocessor = None
        self.loaded = False
    
    def load_models(self):
        """Carga todos los modelos y preprocessor"""
        try:
            logger.info("Iniciando carga de modelos...")
            
            # Cargar preprocessor
            if os.path.exists(MODELS['preprocessor']):
                self.preprocessor = joblib.load(MODELS['preprocessor'])
                logger.info("✅ Preprocessor cargado")
            else:
                raise FileNotFoundError(f"Preprocessor no encontrado: {MODELS['preprocessor']}")
            
            # Cargar modelos
            for model_name in ['random_forest', 'xgboost']:
                model_path = MODELS[model_name]
                if os.path.exists(model_path):
                    self.models[model_name] = joblib.load(model_path)
                    logger.info(f"✅ {model_name} cargado")
                else:
                    logger.warning(f"⚠️ {model_name} no encontrado: {model_path}")
            
            self.loaded = True
            logger.info(f"✅ Carga completada: {len(self.models)} modelos disponibles")
            
        except Exception as e:
            logger.error(f"❌ Error cargando modelos: {str(e)}")
            raise
    
    def get_model(self, model_name: str):
        """Obtiene un modelo específico"""
        if not self.loaded:
            self.load_models()
        return self.models.get(model_name)
    
    def get_preprocessor(self):
        """Obtiene el preprocessor"""
        if not self.loaded:
            self.load_models()
        return self.preprocessor
    
    def get_all_models(self):
        """Obtiene todos los modelos"""
        if not self.loaded:
            self.load_models()
        return self.models

# Instancia global del cargador
model_loader = ModelLoader()

# ============================================================================
# VALIDACIÓN DE DATOS
# ============================================================================

def validate_input_data(data: Dict) -> Tuple[bool, str]:
    """
    Valida los datos de entrada
    
    Returns:
        Tuple[bool, str]: (es_valido, mensaje_error)
    """
    # Verificar que todas las features necesarias estén presentes
    missing_features = set(EXPECTED_FEATURES) - set(data.keys())
    if missing_features:
        return False, f"Faltan variables requeridas: {', '.join(missing_features)}"
    
    # Validar valores categóricos
    for feature, valid_values in VALID_VALUES.items():
        if feature in data:
            value = data[feature]
            if value not in valid_values:
                return False, f"Valor inválido para {feature}: {value}. Valores válidos: {valid_values}"
    
    # Validar rangos numéricos
    for feature, (min_val, max_val) in NUMERIC_RANGES.items():
        if feature in data:
            value = data[feature]
            try:
                value = float(value)
                if not (min_val <= value <= max_val):
                    return False, f"Valor fuera de rango para {feature}: {value}. Rango válido: [{min_val}, {max_val}]"
            except (ValueError, TypeError):
                return False, f"Valor no numérico para {feature}: {value}"
    
    return True, "OK"

def preprocess_input(data: Dict) -> pd.DataFrame:
    """
    Convierte los datos de entrada en un DataFrame con el formato esperado
    
    Args:
        data: Diccionario con los datos del animal
    
    Returns:
        pd.DataFrame: DataFrame listo para el preprocessor
    """
    # Crear DataFrame con una fila
    df = pd.DataFrame([data])
    
    # Asegurar que las columnas estén en el orden correcto
    df = df[EXPECTED_FEATURES]
    
    return df

# ============================================================================
# FUNCIONES DE PREDICCIÓN
# ============================================================================

def predict_single_model(model, preprocessor, data_df: pd.DataFrame) -> Dict:
    """
    Realiza predicción con un solo modelo
    
    Args:
        model: Modelo de scikit-learn
        preprocessor: Preprocessor entrenado
        data_df: DataFrame con los datos
    
    Returns:
        Dict con predicción y probabilidades
    """
    try:
        # Preprocesar datos
        X_processed = preprocessor.transform(data_df)
        
        # Predicción
        prediction = int(model.predict(X_processed)[0])
        probabilities = model.predict_proba(X_processed)[0].tolist()
        
        return {
            'prediccion': prediction,
            'probabilidad_no_gestante': round(probabilities[0] * 100, 2),
            'probabilidad_gestante': round(probabilities[1] * 100, 2),
            'confianza': get_confidence_level(probabilities[1])
        }
    except Exception as e:
        logger.error(f"Error en predicción: {str(e)}")
        raise

def get_confidence_level(probability: float) -> str:
    """Determina el nivel de confianza basado en la probabilidad"""
    if probability > 0.7:
        return 'Alta'
    elif probability > 0.5:
        return 'Media'
    else:
        return 'Baja'

def get_recommendation(avg_probability: float) -> str:
    """Genera recomendación basada en la probabilidad promedio"""
    if avg_probability > 0.7:
        return 'Proceder con IATF - Alta probabilidad de éxito'
    elif avg_probability > 0.5:
        return 'Proceder con IATF con precaución'
    elif avg_probability > 0.3:
        return 'Evaluar factores de riesgo antes de proceder'
    else:
        return 'NO proceder - Mejorar condiciones del animal antes de IATF'

def get_risk_factors(data: Dict, avg_probability: float) -> List[str]:
    """Identifica factores de riesgo en los datos"""
    risk_factors = []
    
    # Condición ovárica
    if data.get('condicion_ov_od') in ['I', 'A'] or data.get('condicion_ov_oi') in ['I', 'A']:
        risk_factors.append('Condición ovárica desfavorable (Inactivo o Anestro)')
    
    # Tono uterino
    if data.get('tono_uterino', 100) < 60:
        risk_factors.append('Tono uterino bajo (<60%)')
    
    # Sin tratamiento
    if data.get('tratamiento') == 'NINGUNO':
        risk_factors.append('Sin tratamiento de tonificación')
    
    # BCS bajo
    if data.get('bcs', 3) < 3:
        risk_factors.append('Condición corporal baja (BCS < 3)')
    
    # Días posparto
    if data.get('dias_posparto', 100) < 60:
        risk_factors.append('Periodo posparto insuficiente (<60 días)')
    
    # Sin desparasitación
    if data.get('desparasitacion') == 0:
        risk_factors.append('Animal no desparasitado')
    
    # Hora IATF
    if data.get('hora_iatf_score', 2) < 1:
        risk_factors.append('Hora de IATF subóptima')
    
    # Calidad semental
    if data.get('semental_tasa_prenez', 100) < 60:
        risk_factors.append('Semental con baja tasa de preñez histórica')
    
    return risk_factors

# ============================================================================
# ENDPOINTS DE LA API
# ============================================================================

@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint para verificar el estado de la API"""
    try:
        models_status = {
            name: os.path.exists(path) 
            for name, path in MODELS.items()
        }
        
        return jsonify({
            'status': 'healthy',
            'timestamp': datetime.now().isoformat(),
            'models_available': models_status,
            'models_loaded': model_loader.loaded
        }), 200
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Endpoint principal para predicciones
    
    Formato esperado del request:
    {
        "data": {
            "condicion_ov_od": "C",
            "condicion_ov_oi": "CL",
            "tono_uterino": 70,
            "tratamiento": "T2",
            "edad_animal": 5,
            "bcs": 3,
            "dias_posparto": 95,
            "num_partos": 2,
            "dias_tonificacion": 45,
            "sal_mineral": 110,
            "desparasitacion": 1,
            "hora_iatf_score": 2,
            "epoca_año": "INVIERNO",
            "semental_tasa_prenez": 72
        },
        "models": ["random_forest", "xgboost", "mlp"]  // Opcional, por defecto usa todos
    }
    """
    try:
        # Obtener datos del request
        request_data = request.get_json()
        
        if not request_data or 'data' not in request_data:
            return jsonify({
                'error': 'Formato de request inválido',
                'message': 'Se requiere un objeto "data" con las variables del animal'
            }), 400
        
        input_data = request_data['data']
        requested_models = request_data.get('models', ['random_forest', 'xgboost', 'mlp'])
        
        # Validar datos de entrada
        is_valid, error_message = validate_input_data(input_data)
        if not is_valid:
            return jsonify({
                'error': 'Datos de entrada inválidos',
                'message': error_message
            }), 400
        
        # Preprocesar datos
        data_df = preprocess_input(input_data)
        
        # Obtener modelos y preprocessor
        preprocessor = model_loader.get_preprocessor()
        models = model_loader.get_all_models()
        
        # Realizar predicciones con cada modelo solicitado
        predictions = {}
        probabilities = []
        
        for model_name in requested_models:
            if model_name not in models:
                logger.warning(f"Modelo {model_name} no disponible, saltando...")
                continue
            
            model = models[model_name]
            result = predict_single_model(model, preprocessor, data_df)
            
            # Agregar métricas del modelo
            if model_name in MODEL_METRICS:
                result['metrics'] = MODEL_METRICS[model_name]
            
            predictions[model_name] = result
            probabilities.append(result['probabilidad_gestante'] / 100)
        
        # Calcular consenso
        if probabilities:
            avg_probability = np.mean(probabilities)
            consensus_prediction = 1 if avg_probability > 0.5 else 0
        else:
            return jsonify({
                'error': 'No hay modelos disponibles para predicción'
            }), 500
        
        # Obtener factores de riesgo
        risk_factors = get_risk_factors(input_data, avg_probability)
        
        # Preparar respuesta
        response = {
            'success': True,
            'timestamp': datetime.now().isoformat(),
            'predictions': predictions,
            'consensus': {
                'prediccion': consensus_prediction,
                'prediccion_texto': 'GESTANTE' if consensus_prediction == 1 else 'NO GESTANTE',
                'probabilidad_promedio': round(avg_probability * 100, 2),
                'confianza': get_confidence_level(avg_probability),
                'recomendacion': get_recommendation(avg_probability),
                'metrics': MODEL_METRICS.get('consensus', {})
            },
            'model_metrics': MODEL_METRICS,
            'feature_importance': FEATURE_IMPORTANCE,
            'risk_factors': risk_factors,
            'input_data': input_data
        }
        
        logger.info(f"Predicción exitosa: {consensus_prediction} ({avg_probability*100:.1f}%)")
        
        return jsonify(response), 200
        
    except Exception as e:
        logger.error(f"Error en predicción: {str(e)}", exc_info=True)
        return jsonify({
            'error': 'Error interno del servidor',
            'message': str(e)
        }), 500

@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """
    Endpoint para predicciones en lote
    
    Formato esperado:
    {
        "animals": [
            {"condicion_ov_od": "C", ...},
            {"condicion_ov_od": "FD", ...}
        ],
        "models": ["random_forest", "xgboost"]
    }
    """
    try:
        request_data = request.get_json()
        
        if not request_data or 'animals' not in request_data:
            return jsonify({
                'error': 'Formato de request inválido',
                'message': 'Se requiere un array "animals" con los datos de los animales'
            }), 400
        
        animals = request_data['animals']
        requested_models = request_data.get('models', ['random_forest', 'xgboost', 'mlp'])
        
        # Validar que no haya demasiados animales
        if len(animals) > 100:
            return jsonify({
                'error': 'Demasiados animales',
                'message': 'El límite es 100 animales por request'
            }), 400
        
        # Procesar cada animal
        results = []
        errors = []
        
        for idx, animal_data in enumerate(animals):
            try:
                # Validar datos
                is_valid, error_message = validate_input_data(animal_data)
                if not is_valid:
                    errors.append({
                        'index': idx,
                        'error': error_message
                    })
                    continue
                
                # Preprocesar
                data_df = preprocess_input(animal_data)
                
                # Predecir
                preprocessor = model_loader.get_preprocessor()
                models = model_loader.get_all_models()
                
                predictions = {}
                probabilities = []
                
                for model_name in requested_models:
                    if model_name in models:
                        result = predict_single_model(models[model_name], preprocessor, data_df)
                        predictions[model_name] = result
                        probabilities.append(result['probabilidad_gestante'] / 100)
                
                avg_probability = np.mean(probabilities) if probabilities else 0
                consensus_prediction = 1 if avg_probability > 0.5 else 0
                
                results.append({
                    'index': idx,
                    'prediccion': consensus_prediction,
                    'probabilidad_promedio': round(avg_probability * 100, 2),
                    'predictions': predictions
                })
                
            except Exception as e:
                errors.append({
                    'index': idx,
                    'error': str(e)
                })
        
        return jsonify({
            'success': True,
            'timestamp': datetime.now().isoformat(),
            'total_animals': len(animals),
            'successful_predictions': len(results),
            'failed_predictions': len(errors),
            'results': results,
            'errors': errors if errors else None
        }), 200
        
    except Exception as e:
        logger.error(f"Error en predicción batch: {str(e)}", exc_info=True)
        return jsonify({
            'error': 'Error interno del servidor',
            'message': str(e)
        }), 500

@app.route('/api/models/info', methods=['GET'])
def models_info():
    """Endpoint para obtener información sobre los modelos disponibles"""
    try:
        models = model_loader.get_all_models()
        
        models_info = {}
        for model_name, model in models.items():
            info = {
                'type': type(model).__name__,
                'available': True
            }
            
            # Agregar métricas si existen
            if model_name in MODEL_METRICS:
                info['metrics'] = MODEL_METRICS[model_name]
            
            models_info[model_name] = info
        
        return jsonify({
            'success': True,
            'models': models_info,
            'feature_importance': FEATURE_IMPORTANCE,
            'expected_features': EXPECTED_FEATURES,
            'valid_values': VALID_VALUES,
            'numeric_ranges': NUMERIC_RANGES
        }), 200
        
    except Exception as e:
        return jsonify({
            'error': 'Error obteniendo información de modelos',
            'message': str(e)
        }), 500

@app.route('/api/models/metrics', methods=['GET'])
def get_model_metrics():
    """Endpoint para obtener métricas de los modelos"""
    try:
        return jsonify({
            'success': True,
            'timestamp': datetime.now().isoformat(),
            'metrics': MODEL_METRICS,
            'feature_importance': FEATURE_IMPORTANCE,
            'description': {
                'accuracy': 'Precisión general del modelo (0-1)',
                'precision': 'Precisión de predicciones positivas (0-1)',
                'recall': 'Sensibilidad - capacidad de detectar positivos (0-1)',
                'f1_score': 'Media armónica de precision y recall (0-1)',
                'roc_auc': 'Área bajo la curva ROC - capacidad discriminativa (0-1)'
            }
        }), 200
    except Exception as e:
        return jsonify({
            'error': 'Error obteniendo métricas',
            'message': str(e)
        }), 500

@app.errorhandler(404)
def not_found(error):
    """Manejador de rutas no encontradas"""
    return jsonify({
        'error': 'Endpoint no encontrado',
        'message': 'La ruta solicitada no existe'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    """Manejador de errores internos"""
    logger.error(f"Error interno: {str(error)}", exc_info=True)
    return jsonify({
        'error': 'Error interno del servidor',
        'message': 'Ha ocurrido un error inesperado'
    }), 500

# ============================================================================
# INICIALIZACIÓN
# ============================================================================

if __name__ == '__main__':
    # Cargar modelos al iniciar
    try:
        logger.info("="*60)
        logger.info("BOVIPRED API - Iniciando servidor...")
        logger.info("="*60)
        
        model_loader.load_models()
        
        logger.info("✅ API lista para recibir peticiones")
        logger.info("="*60)
        
        # Configuración del servidor
        port = int(os.getenv('PORT', 5000))
        debug = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
        
        app.run(
            host='0.0.0.0',
            port=port,
            debug=debug
        )
        
    except Exception as e:
        logger.error(f"❌ Error fatal al iniciar la API: {str(e)}", exc_info=True)
        exit(1)