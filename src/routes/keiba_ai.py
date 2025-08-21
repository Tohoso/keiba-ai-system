"""
競馬AI予想システムのAPIルート
"""

from flask import Blueprint, request, jsonify
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import sys
import traceback

# パスの追加
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from keiba_ai.data_collection import NetkeibaScraper, DataFetcher
from keiba_ai.preprocessing import DataPreprocessor
from keiba_ai.feature_engineering import FeatureCreator
from keiba_ai.models import KeibaModel

keiba_bp = Blueprint('keiba', __name__)

# グローバル変数でインスタンスを保持
scraper = None
data_fetcher = None
preprocessor = None
feature_creator = None
model = None

def initialize_components():
    """コンポーネントの初期化"""
    global scraper, data_fetcher, preprocessor, feature_creator, model
    
    if scraper is None:
        scraper = NetkeibaScraper(headless=True)
    if data_fetcher is None:
        data_fetcher = DataFetcher()
    if preprocessor is None:
        preprocessor = DataPreprocessor()
    if feature_creator is None:
        feature_creator = FeatureCreator()
    if model is None:
        model = KeibaModel(task_type='regression')

@keiba_bp.route('/status', methods=['GET'])
def get_status():
    """システムの状態を取得"""
    try:
        initialize_components()
        
        # 利用可能なデータ年を取得
        available_years = data_fetcher.get_available_years()
        
        # モデルの状態を取得
        model_info = model.get_model_info()
        
        return jsonify({
            'status': 'success',
            'system_status': 'ready',
            'available_years': available_years,
            'model_info': model_info,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 500

@keiba_bp.route('/data/collect', methods=['POST'])
def collect_data():
    """データ収集を実行"""
    try:
        initialize_components()
        
        data = request.get_json()
        year = data.get('year', datetime.now().year)
        
        # データ収集を実行
        stats = data_fetcher.fetch_year_data(year)
        
        return jsonify({
            'status': 'success',
            'message': f'{year}年のデータ収集が完了しました',
            'stats': stats
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 500

@keiba_bp.route('/data/recent', methods=['POST'])
def collect_recent_data():
    """最近のデータを収集"""
    try:
        initialize_components()
        
        data = request.get_json()
        days = data.get('days', 7)
        
        # 最近のデータを収集
        stats = data_fetcher.fetch_recent_data(days)
        
        return jsonify({
            'status': 'success',
            'message': f'過去{days}日分のデータ収集が完了しました',
            'stats': stats
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 500

@keiba_bp.route('/model/train', methods=['POST'])
def train_model():
    """モデルを学習"""
    try:
        initialize_components()
        
        data = request.get_json()
        years = data.get('years', [2023])
        target_type = data.get('target_type', 'rank')
        
        # データの読み込み
        all_race_results = []
        all_horse_results = []
        
        for year in years:
            race_results = data_fetcher.load_race_results(year)
            horse_results = data_fetcher.load_horse_results(year)
            
            if race_results is not None:
                all_race_results.append(race_results)
            if horse_results is not None:
                all_horse_results.append(horse_results)
        
        if not all_race_results:
            return jsonify({
                'status': 'error',
                'message': '学習用データが見つかりません'
            }), 400
        
        # データの結合
        combined_race_results = pd.concat(all_race_results, ignore_index=True)
        combined_horse_results = pd.concat(all_horse_results, ignore_index=True) if all_horse_results else pd.DataFrame()
        
        # 前処理
        processed_data = preprocessor.preprocess_race_results(combined_race_results)
        processed_data = preprocessor.create_target_variable(processed_data, target_type)
        
        # 特徴量作成
        features_data = feature_creator.create_features(processed_data, combined_horse_results)
        
        # 特徴量とターゲットの分離
        feature_columns = feature_creator.get_feature_columns()
        available_features = [col for col in feature_columns if col in features_data.columns]
        
        X = features_data[available_features]
        y = features_data['target']
        
        # 欠損値を含む行を除去
        mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[mask]
        y = y[mask]
        
        if len(X) == 0:
            return jsonify({
                'status': 'error',
                'message': '有効な学習データがありません'
            }), 400
        
        # モデル学習
        results = model.train(X, y)
        
        # モデル保存
        model_path = f"data/models/keiba_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
        model.save_model(model_path)
        
        return jsonify({
            'status': 'success',
            'message': 'モデル学習が完了しました',
            'results': {
                'train_score': float(results['train_score']),
                'val_score': float(results['val_score']),
                'best_iteration': int(results['best_iteration']),
                'num_features': len(available_features),
                'num_samples': len(X)
            },
            'model_path': model_path
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 500

@keiba_bp.route('/model/predict', methods=['POST'])
def predict_race():
    """レース予測を実行"""
    try:
        initialize_components()
        
        data = request.get_json()
        race_id = data.get('race_id')
        
        if not race_id:
            return jsonify({
                'status': 'error',
                'message': 'race_idが必要です'
            }), 400
        
        # レースデータを取得
        race_result = scraper.scrape_race_results(race_id)
        
        if race_result is None:
            return jsonify({
                'status': 'error',
                'message': 'レースデータが取得できませんでした'
            }), 400
        
        # 前処理
        processed_data = preprocessor.preprocess_race_results(race_result)
        
        # 特徴量作成（簡易版）
        features_data = feature_creator.create_features(processed_data, pd.DataFrame())
        
        # 予測実行
        feature_columns = feature_creator.get_feature_columns()
        available_features = [col for col in feature_columns if col in features_data.columns]
        
        X = features_data[available_features]
        
        # 欠損値を0で補完
        X = X.fillna(0)
        
        predictions = model.predict(X)
        
        # 結果の整理
        results = []
        for i, (_, row) in enumerate(features_data.iterrows()):
            results.append({
                'umaban': int(row.get('umaban', i+1)),
                'horse_name': str(row.get('horse_name', f'馬{i+1}')),
                'predicted_rank': float(predictions[i]),
                'jockey': str(row.get('jockey', '')),
                'odds': float(row.get('tansho_odds', 0)) if pd.notna(row.get('tansho_odds')) else None
            })
        
        # 予測着順でソート
        results.sort(key=lambda x: x['predicted_rank'])
        
        return jsonify({
            'status': 'success',
            'race_id': race_id,
            'predictions': results,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 500

@keiba_bp.route('/model/feature_importance', methods=['GET'])
def get_feature_importance():
    """特徴量重要度を取得"""
    try:
        initialize_components()
        
        top_n = request.args.get('top_n', 20, type=int)
        
        importance_df = model.get_feature_importance(top_n)
        
        importance_list = []
        for _, row in importance_df.iterrows():
            importance_list.append({
                'feature': row['feature'],
                'importance': float(row['importance'])
            })
        
        return jsonify({
            'status': 'success',
            'feature_importance': importance_list
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 500

@keiba_bp.route('/race/search', methods=['GET'])
def search_races():
    """レース検索"""
    try:
        initialize_components()
        
        date = request.args.get('date', datetime.now().strftime('%Y-%m-%d'))
        
        # 指定日のレースIDを取得
        race_ids = scraper.scrape_race_ids(date)
        
        races = []
        for race_id in race_ids[:10]:  # 最大10レース
            race_result = scraper.scrape_race_results(race_id)
            if race_result is not None and len(race_result) > 0:
                race_info = {
                    'race_id': race_id,
                    'race_name': race_result.get('race_name', [''])[0] if 'race_name' in race_result.columns else '',
                    'place': race_result.get('place', [''])[0] if 'place' in race_result.columns else '',
                    'num_horses': len(race_result)
                }
                races.append(race_info)
        
        return jsonify({
            'status': 'success',
            'date': date,
            'races': races
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e),
            'traceback': traceback.format_exc()
        }), 500

@keiba_bp.errorhandler(404)
def not_found(error):
    return jsonify({'status': 'error', 'message': 'エンドポイントが見つかりません'}), 404

@keiba_bp.errorhandler(500)
def internal_error(error):
    return jsonify({'status': 'error', 'message': 'サーバー内部エラーが発生しました'}), 500

