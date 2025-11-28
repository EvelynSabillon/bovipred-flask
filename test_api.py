"""
Script de Prueba para BOVIPRED API
Valida el funcionamiento correcto de todos los endpoints
"""

import requests
import json
from typing import Dict
import sys

# Configuración
API_URL = "http://localhost:5000"

# Colores para terminal
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

def print_success(message: str):
    print(f"{Colors.GREEN}✓ {message}{Colors.END}")

def print_error(message: str):
    print(f"{Colors.RED}✗ {message}{Colors.END}")

def print_info(message: str):
    print(f"{Colors.BLUE}ℹ {message}{Colors.END}")

def print_warning(message: str):
    print(f"{Colors.YELLOW}⚠ {message}{Colors.END}")

# ============================================================================
# CASOS DE PRUEBA
# ============================================================================

# Caso positivo (alta probabilidad)
CASO_POSITIVO = {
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
}

# Caso negativo (baja probabilidad)
CASO_NEGATIVO = {
    "condicion_ov_od": "I",
    "condicion_ov_oi": "A",
    "tono_uterino": 35,
    "tratamiento": "NINGUNO",
    "edad_animal": 9,
    "bcs": 2,
    "dias_posparto": 45,
    "num_partos": 6,
    "dias_tonificacion": 0,
    "sal_mineral": 60,
    "desparasitacion": 0,
    "hora_iatf_score": 0,
    "epoca_año": "LLUVIAS",
    "semental_tasa_prenez": 45
}

# ============================================================================
# FUNCIONES DE PRUEBA
# ============================================================================

def test_health_check():
    """Prueba el endpoint de health check"""
    print_info("Probando health check...")
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            if data.get('status') == 'healthy':
                print_success(f"Health check OK - {data.get('timestamp')}")
                return True
            else:
                print_error(f"API no saludable: {data}")
                return False
        else:
            print_error(f"Health check falló: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Error conectando a la API: {str(e)}")
        return False

def test_models_info():
    """Prueba el endpoint de información de modelos"""
    print_info("Probando información de modelos...")
    try:
        response = requests.get(f"{API_URL}/api/models/info", timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            models = data.get('models', {})
            print_success(f"Modelos disponibles: {', '.join(models.keys())}")
            return True
        else:
            print_error(f"Error obteniendo info de modelos: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_prediction(caso: Dict, nombre_caso: str):
    """Prueba una predicción individual"""
    print_info(f"Probando predicción: {nombre_caso}...")
    try:
        payload = {
            "data": caso,
            "models": ["random_forest", "xgboost", "mlp"]
        }
        
        response = requests.post(
            f"{API_URL}/api/predict",
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            consensus = data.get('consensus', {})
            
            print_success(f"Predicción exitosa:")
            print(f"  • Resultado: {consensus.get('prediccion_texto')}")
            print(f"  • Probabilidad: {consensus.get('probabilidad_promedio')}%")
            print(f"  • Confianza: {consensus.get('confianza')}")
            print(f"  • Recomendación: {consensus.get('recomendacion')}")
            
            risk_factors = data.get('risk_factors', [])
            if risk_factors:
                print(f"  • Factores de riesgo: {len(risk_factors)}")
                for factor in risk_factors:
                    print(f"    - {factor}")
            
            return True
        else:
            print_error(f"Error en predicción: {response.status_code}")
            print(response.json())
            return False
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_batch_prediction():
    """Prueba predicción en lote"""
    print_info("Probando predicción en lote...")
    try:
        payload = {
            "animals": [CASO_POSITIVO, CASO_NEGATIVO],
            "models": ["random_forest", "xgboost"]
        }
        
        response = requests.post(
            f"{API_URL}/api/predict/batch",
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            print_success(f"Predicción batch exitosa:")
            print(f"  • Total animales: {data.get('total_animals')}")
            print(f"  • Predicciones exitosas: {data.get('successful_predictions')}")
            print(f"  • Predicciones fallidas: {data.get('failed_predictions')}")
            return True
        else:
            print_error(f"Error en predicción batch: {response.status_code}")
            print(response.json())
            return False
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

def test_invalid_data():
    """Prueba validación de datos inválidos"""
    print_info("Probando validación de datos inválidos...")
    try:
        # Caso con datos inválidos
        caso_invalido = CASO_POSITIVO.copy()
        caso_invalido['tono_uterino'] = 150  # Valor fuera de rango
        
        payload = {"data": caso_invalido}
        
        response = requests.post(
            f"{API_URL}/api/predict",
            json=payload,
            timeout=30
        )
        
        if response.status_code == 400:
            print_success("Validación de datos incorrectos funciona correctamente")
            return True
        else:
            print_warning(f"Se esperaba código 400, se obtuvo: {response.status_code}")
            return False
    except Exception as e:
        print_error(f"Error: {str(e)}")
        return False

# ============================================================================
# EJECUTAR PRUEBAS
# ============================================================================

def run_all_tests():
    """Ejecuta todas las pruebas"""
    print("\n" + "="*60)
    print("BOVIPRED API - Suite de Pruebas")
    print("="*60 + "\n")
    
    tests = [
        ("Health Check", test_health_check),
        ("Models Info", test_models_info),
        ("Predicción Positiva", lambda: test_prediction(CASO_POSITIVO, "Caso Positivo")),
        ("Predicción Negativa", lambda: test_prediction(CASO_NEGATIVO, "Caso Negativo")),
        ("Predicción Batch", test_batch_prediction),
        ("Validación de Datos", test_invalid_data),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'─'*60}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print_error(f"Error ejecutando prueba '{test_name}': {str(e)}")
            results.append((test_name, False))
        print()
    
    # Resumen
    print("="*60)
    print("RESUMEN DE PRUEBAS")
    print("="*60 + "\n")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        color = Colors.GREEN if result else Colors.RED
        print(f"{color}{status}{Colors.END} - {test_name}")
    
    print(f"\n{Colors.BLUE}Total: {passed}/{total} pruebas pasadas{Colors.END}")
    
    if passed == total:
        print(f"\n{Colors.GREEN}🎉 ¡Todas las pruebas pasaron exitosamente!{Colors.END}\n")
        return 0
    else:
        print(f"\n{Colors.RED}⚠️  Algunas pruebas fallaron{Colors.END}\n")
        return 1

if __name__ == "__main__":
    print(f"\nConectando a: {API_URL}")
    print("Asegúrate de que la API esté ejecutándose en ese puerto.\n")
    
    exit_code = run_all_tests()
    sys.exit(exit_code)
