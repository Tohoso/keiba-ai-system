#!/usr/bin/env python3
"""
競馬AI予想システムのテストスクリプト

システムの各コンポーネントが正常に動作するかテストします。
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import traceback

# パスの追加
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from keiba_ai.preprocessing import DataPreprocessor
from keiba_ai.feature_engineering import FeatureCreator
from keiba_ai.models import KeibaModel

def create_sample_race_data():
    """サンプルレースデータを作成"""
    print("サンプルレースデータを作成中...")
    
    # サンプルレースデータ
    race_data = []
    
    for race_id in range(1, 6):  # 5レース分
        for horse_num in range(1, 13):  # 12頭立て
            race_data.append({
                'race_id': f'202312{race_id:02d}01',
                'horse_id': f'horse_{race_id}_{horse_num:02d}',
                'date': '2023-12-01',
                'rank': np.random.randint(1, 13),
                'umaban': horse_num,
                'wakuban': ((horse_num - 1) // 2) + 1,
                'horse_name': f'テスト馬{horse_num}',
                'sex_age': f'牡{np.random.randint(3, 8)}',
                'impost': 54 + np.random.randint(-2, 3),
                'jockey': f'騎手{np.random.randint(1, 21)}',
                'trainer': f'調教師{np.random.randint(1, 11)}',
                'popularity': np.random.randint(1, 13),
                'tansho_odds': np.random.uniform(1.5, 50.0),
                'weight_info': f'{450 + np.random.randint(-30, 31)}({np.random.randint(-10, 11):+d})',
                'time': f'1:{20 + np.random.randint(0, 40)}.{np.random.randint(0, 10)}',
                'race_conditions': f'芝{1600 + np.random.randint(-400, 401)}m 晴 良',
                'place': '東京'
            })
    
    return pd.DataFrame(race_data)

def create_sample_horse_data():
    """サンプル馬データを作成"""
    print("サンプル馬データを作成中...")
    
    horse_data = []
    
    for race_id in range(1, 6):
        for horse_num in range(1, 13):
            horse_id = f'horse_{race_id}_{horse_num:02d}'
            
            # 各馬の過去成績を3-5戦分作成
            for past_race in range(3, 6):
                past_date = datetime(2023, 12, 1) - timedelta(days=past_race * 30)
                horse_data.append({
                    'horse_id': horse_id,
                    'date': past_date.strftime('%Y-%m-%d'),
                    'rank': np.random.randint(1, 13),
                    'prize': np.random.randint(0, 1000) * 1000,
                    'race_name': f'過去レース{past_race}'
                })
    
    return pd.DataFrame(horse_data)

def test_preprocessing():
    """前処理のテスト"""
    print("\n=== 前処理テスト ===")
    
    try:
        # サンプルデータ作成
        race_data = create_sample_race_data()
        
        # 前処理実行
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.preprocess_race_results(race_data)
        
        print(f"前処理前: {race_data.shape}")
        print(f"前処理後: {processed_data.shape}")
        print("前処理テスト: ✅ 成功")
        
        return processed_data
        
    except Exception as e:
        print(f"前処理テスト: ❌ 失敗 - {e}")
        traceback.print_exc()
        return None

def test_feature_engineering(processed_data, horse_data):
    """特徴量エンジニアリングのテスト"""
    print("\n=== 特徴量エンジニアリングテスト ===")
    
    try:
        # 特徴量作成
        feature_creator = FeatureCreator()
        features_data = feature_creator.create_features(processed_data, horse_data)
        
        print(f"特徴量作成後: {features_data.shape}")
        print(f"特徴量列数: {len(features_data.columns)}")
        print("特徴量エンジニアリングテスト: ✅ 成功")
        
        return features_data
        
    except Exception as e:
        print(f"特徴量エンジニアリングテスト: ❌ 失敗 - {e}")
        traceback.print_exc()
        return None

def test_model_training(features_data):
    """モデル学習のテスト"""
    print("\n=== モデル学習テスト ===")
    
    try:
        # 目的変数の作成
        preprocessor = DataPreprocessor()
        features_data = preprocessor.create_target_variable(features_data, 'rank')
        
        # 特徴量とターゲットの分離
        feature_creator = FeatureCreator()
        feature_columns = feature_creator.get_feature_columns()
        available_features = [col for col in feature_columns if col in features_data.columns]
        
        X = features_data[available_features]
        y = features_data['target']
        
        # 欠損値処理
        X = X.fillna(0)
        y = y.fillna(y.mean())
        
        print(f"学習データ: X={X.shape}, y={y.shape}")
        
        # モデル学習
        model = KeibaModel(task_type='regression')
        results = model.train(X, y, validation_split=0.3, num_boost_round=100)
        
        print(f"学習スコア: {results['train_score']:.4f}")
        print(f"検証スコア: {results['val_score']:.4f}")
        print("モデル学習テスト: ✅ 成功")
        
        return model, X, y
        
    except Exception as e:
        print(f"モデル学習テスト: ❌ 失敗 - {e}")
        traceback.print_exc()
        return None, None, None

def test_prediction(model, X):
    """予測のテスト"""
    print("\n=== 予測テスト ===")
    
    try:
        if model is None:
            print("予測テスト: ❌ モデルが利用できません")
            return
        
        # 予測実行
        predictions = model.predict(X.head(12))  # 1レース分（12頭）
        
        print(f"予測結果: {predictions[:5]}...")  # 最初の5頭分表示
        print("予測テスト: ✅ 成功")
        
    except Exception as e:
        print(f"予測テスト: ❌ 失敗 - {e}")
        traceback.print_exc()

def test_feature_importance(model):
    """特徴量重要度のテスト"""
    print("\n=== 特徴量重要度テスト ===")
    
    try:
        if model is None:
            print("特徴量重要度テスト: ❌ モデルが利用できません")
            return
        
        # 特徴量重要度取得
        importance_df = model.get_feature_importance(top_n=10)
        
        print("上位10特徴量:")
        for _, row in importance_df.head(10).iterrows():
            print(f"  {row['feature']}: {row['importance']:.2f}")
        
        print("特徴量重要度テスト: ✅ 成功")
        
    except Exception as e:
        print(f"特徴量重要度テスト: ❌ 失敗 - {e}")
        traceback.print_exc()

def main():
    """メインテスト関数"""
    print("🏇 競馬AI予想システム テスト開始")
    print("=" * 50)
    
    # サンプルデータ作成
    horse_data = create_sample_horse_data()
    
    # 各コンポーネントのテスト
    processed_data = test_preprocessing()
    
    if processed_data is not None:
        features_data = test_feature_engineering(processed_data, horse_data)
        
        if features_data is not None:
            model, X, y = test_model_training(features_data)
            
            if model is not None:
                test_prediction(model, X)
                test_feature_importance(model)
    
    print("\n" + "=" * 50)
    print("🏇 競馬AI予想システム テスト完了")

if __name__ == "__main__":
    main()

