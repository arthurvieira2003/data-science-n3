"""
Script de Deploy - Carregamento e Uso do Modelo

Este script demonstra como carregar o modelo treinado e fazer previsões
em novos dados.
"""

import pandas as pd
import numpy as np
import joblib
import os

# Caminhos dos arquivos
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'modelo_final.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'scripts', 'scaler.pkl')
FEATURE_NAMES_PATH = os.path.join(BASE_DIR, 'scripts', 'feature_names.pkl')


def carregar_modelo():
    """Carrega o modelo treinado e os pré-processadores"""
    print("Carregando modelo e pré-processadores...")
    
    modelo = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = joblib.load(FEATURE_NAMES_PATH)
    
    print("✓ Modelo carregado com sucesso!")
    print(f"✓ Scaler carregado com sucesso!")
    print(f"✓ Features: {len(feature_names)} variáveis\n")
    
    return modelo, scaler, feature_names


def preparar_dados(novo_dado, feature_names):
    """
    Prepara um novo dado para predição
    
    Parâmetros:
    -----------
    novo_dado : dict
        Dicionário com as características do novo aluno
    feature_names : list
        Lista com os nomes das features esperadas pelo modelo
    
    Retorna:
    --------
    pd.DataFrame
        DataFrame preparado e codificado
    """
    # Criar DataFrame a partir do dicionário
    df_novo = pd.DataFrame([novo_dado])
    
    # Identificar variáveis categóricas
    categorical_cols = ['nivel_educacao_pais', 'genero', 'apoio_familiar', 'recursos_educacionais']
    
    # Aplicar One-Hot Encoding (mesmo processo do treinamento)
    df_encoded = pd.get_dummies(df_novo, columns=categorical_cols, drop_first=True)
    
    # Garantir que todas as colunas esperadas pelo modelo existam
    for col in feature_names:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    
    # Reordenar colunas na ordem esperada pelo modelo
    df_encoded = df_encoded[feature_names]
    
    return df_encoded


def fazer_predicao(modelo, scaler, novo_dado, feature_names):
    """
    Faz uma predição usando o modelo carregado
    
    Parâmetros:
    -----------
    modelo : modelo treinado
        Modelo de machine learning carregado
    scaler : StandardScaler
        Scaler usado no treinamento
    novo_dado : dict
        Dicionário com as características do novo aluno
    feature_names : list
        Lista com os nomes das features esperadas pelo modelo
    
    Retorna:
    --------
    float
        Pontuação prevista em matemática
    """
    # Preparar dados
    dados_preparados = preparar_dados(novo_dado, feature_names)
    
    # Normalizar (usando o mesmo scaler do treinamento)
    dados_normalizados = scaler.transform(dados_preparados)
    
    # Converter para DataFrame para manter nomes das features (evita warnings)
    dados_normalizados_df = pd.DataFrame(dados_normalizados, columns=feature_names)
    
    # Fazer predição
    predicao = modelo.predict(dados_normalizados_df)[0]
    
    return predicao


def main():
    """Função principal - demonstra o uso do modelo"""
    
    print("="*60)
    print("DEMONSTRAÇÃO DE DEPLOY DO MODELO")
    print("="*60)
    print()
    
    # Carregar modelo e pré-processadores
    modelo, scaler, feature_names = carregar_modelo()
    
    # Exemplo 1: Novo aluno
    print("="*60)
    print("EXEMPLO 1: Novo Aluno")
    print("="*60)
    
    novo_aluno_1 = {
        'horas_estudo': 5.5,
        'nivel_educacao_pais': 'Superior',
        'genero': 'F',
        'idade': 17,
        'frequencia_aulas': 96,
        'apoio_familiar': 'Alto',
        'recursos_educacionais': 'Alto'
    }
    
    print("\nCaracterísticas do novo aluno:")
    for key, value in novo_aluno_1.items():
        print(f"  - {key}: {value}")
    
    predicao_1 = fazer_predicao(modelo, scaler, novo_aluno_1, feature_names)
    
    print(f"\n✓ Pontuação prevista em matemática: {predicao_1:.2f} pontos")
    print(f"\nInterpretação: Com base nas características fornecidas,")
    print(f"o modelo prevê que este aluno obterá aproximadamente {predicao_1:.0f} pontos")
    print(f"em uma avaliação de matemática.")
    
    # Exemplo 2: Outro aluno
    print("\n" + "="*60)
    print("EXEMPLO 2: Outro Aluno")
    print("="*60)
    
    novo_aluno_2 = {
        'horas_estudo': 2.0,
        'nivel_educacao_pais': 'Fundamental',
        'genero': 'M',
        'idade': 15,
        'frequencia_aulas': 75,
        'apoio_familiar': 'Baixo',
        'recursos_educacionais': 'Baixo'
    }
    
    print("\nCaracterísticas do novo aluno:")
    for key, value in novo_aluno_2.items():
        print(f"  - {key}: {value}")
    
    predicao_2 = fazer_predicao(modelo, scaler, novo_aluno_2, feature_names)
    
    print(f"\n✓ Pontuação prevista em matemática: {predicao_2:.2f} pontos")
    print(f"\nInterpretação: Com base nas características fornecidas,")
    print(f"o modelo prevê que este aluno obterá aproximadamente {predicao_2:.0f} pontos")
    print(f"em uma avaliação de matemática.")
    
    # Comparação
    print("\n" + "="*60)
    print("COMPARAÇÃO")
    print("="*60)
    diferenca = predicao_1 - predicao_2
    print(f"\nDiferença de pontuação prevista: {diferenca:.2f} pontos")
    print(f"O primeiro aluno tem uma pontuação prevista {diferenca:.0f} pontos maior")
    print(f"que o segundo aluno, o que está alinhado com as diferenças nas")
    print(f"características (mais horas de estudo, melhor nível educacional dos pais,")
    print(f"maior frequência e mais apoio familiar).")
    
    print("\n" + "="*60)
    print("DEPLOY CONCLUÍDO COM SUCESSO!")
    print("="*60)


if __name__ == "__main__":
    main()

