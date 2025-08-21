"""
特徴量作成クラス

競馬予想AIのための包括的な特徴量を作成します。
記事#7で言及された特徴量を中心に実装。
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from sklearn.preprocessing import LabelEncoder

class FeatureCreator:
    """特徴量作成の中核クラス"""
    
    def __init__(self):
        """初期化"""
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # ラベルエンコーダーの辞書
        self.label_encoders = {}
        
        # 特徴量の設定
        self.past_race_windows = [3, 5, 10, 1000]  # 過去成績の集計期間
    
    def create_features(self, race_results: pd.DataFrame, 
                       horse_results: pd.DataFrame) -> pd.DataFrame:
        """
        包括的な特徴量を作成
        
        Args:
            race_results: レース結果データ
            horse_results: 馬の過去成績データ
            
        Returns:
            特徴量が作成されたDataFrame
        """
        self.logger.info("特徴量作成を開始")
        
        # 基本特徴量の作成
        features_df = self._create_basic_features(race_results)
        
        # 馬の過去成績特徴量
        features_df = self._add_horse_past_performance(features_df, horse_results)
        
        # 騎手・調教師の成績特徴量
        features_df = self._add_jockey_trainer_features(features_df, race_results)
        
        # レース条件特徴量
        features_df = self._add_race_condition_features(features_df)
        
        # 相対的特徴量
        features_df = self._add_relative_features(features_df)
        
        # カテゴリカル変数のエンコーディング
        features_df = self._encode_categorical_features(features_df)
        
        # 欠損値の処理
        features_df = self._handle_missing_features(features_df)
        
        self.logger.info(f"特徴量作成完了: {features_df.shape[1]}個の特徴量")
        return features_df
    
    def _create_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        基本特徴量の作成
        記事#7で言及された基本的な特徴量
        """
        features = df.copy()
        
        # 基本情報
        basic_columns = [
            'race_id', 'horse_id', 'date', 'jockey_id', 'trainer_id', 'owner_id',
            'rank', 'umaban', 'wakuban', 'tansho_odds', 'popularity', 'impost',
            'sex_encoded', 'age', 'weight', 'weight_diff', 'race_type', 'around',
            'course_len', 'weather_encoded', 'ground_encoded', 'race_class', 'place'
        ]
        
        # 存在する列のみを選択
        available_columns = [col for col in basic_columns if col in features.columns]
        features = features[available_columns].copy()
        
        # 日付の変換
        if 'date' in features.columns:
            features['date'] = pd.to_datetime(features['date'])
            features['year'] = features['date'].dt.year
            features['month'] = features['date'].dt.month
            features['day_of_week'] = features['date'].dt.dayofweek
        
        # 馬番・枠番の相対的位置
        if 'umaban' in features.columns:
            features['umaban_normalized'] = features.groupby('race_id')['umaban'].transform(
                lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else 0
            )
        
        if 'wakuban' in features.columns:
            features['wakuban_normalized'] = features.groupby('race_id')['wakuban'].transform(
                lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else 0
            )
        
        return features
    
    def _add_horse_past_performance(self, features: pd.DataFrame, 
                                   horse_results: pd.DataFrame) -> pd.DataFrame:
        """
        馬の過去成績特徴量を追加
        記事#7で言及された過去成績集計
        """
        if horse_results.empty:
            self.logger.warning("馬の過去成績データが空です")
            return features
        
        features_with_past = features.copy()
        
        # 各集計期間での過去成績を計算
        for window in self.past_race_windows:
            # 過去N戦の着順統計
            rank_stats = self._calculate_past_rank_stats(horse_results, window)
            features_with_past = features_with_past.merge(
                rank_stats, on='horse_id', how='left', 
                suffixes=('', f'_{window}races')
            )
            
            # 過去N戦の賞金統計
            prize_stats = self._calculate_past_prize_stats(horse_results, window)
            features_with_past = features_with_past.merge(
                prize_stats, on='horse_id', how='left',
                suffixes=('', f'_{window}races')
            )
        
        # 最近の調子（直近3戦の平均着順）
        recent_form = self._calculate_recent_form(horse_results)
        features_with_past = features_with_past.merge(
            recent_form, on='horse_id', how='left'
        )
        
        return features_with_past
    
    def _calculate_past_rank_stats(self, horse_results: pd.DataFrame, 
                                  window: int) -> pd.DataFrame:
        """過去N戦の着順統計を計算"""
        stats_list = []
        
        for horse_id in horse_results['horse_id'].unique():
            horse_data = horse_results[horse_results['horse_id'] == horse_id].copy()
            
            if len(horse_data) == 0:
                continue
            
            # 日付でソート
            if 'date' in horse_data.columns:
                horse_data = horse_data.sort_values('date', ascending=False)
            
            # 過去N戦を取得
            recent_races = horse_data.head(window)
            
            if len(recent_races) > 0 and 'rank' in recent_races.columns:
                rank_mean = recent_races['rank'].mean()
                rank_std = recent_races['rank'].std() if len(recent_races) > 1 else 0
                win_rate = (recent_races['rank'] == 1).mean()
                place_rate = (recent_races['rank'] <= 3).mean()
                
                stats_list.append({
                    'horse_id': horse_id,
                    f'rank_{window}races': rank_mean,
                    f'rank_std_{window}races': rank_std,
                    f'win_rate_{window}races': win_rate,
                    f'place_rate_{window}races': place_rate,
                    f'race_count_{window}races': len(recent_races)
                })
        
        return pd.DataFrame(stats_list)
    
    def _calculate_past_prize_stats(self, horse_results: pd.DataFrame, 
                                   window: int) -> pd.DataFrame:
        """過去N戦の賞金統計を計算"""
        stats_list = []
        
        for horse_id in horse_results['horse_id'].unique():
            horse_data = horse_results[horse_results['horse_id'] == horse_id].copy()
            
            if len(horse_data) == 0:
                continue
            
            # 日付でソート
            if 'date' in horse_data.columns:
                horse_data = horse_data.sort_values('date', ascending=False)
            
            # 過去N戦を取得
            recent_races = horse_data.head(window)
            
            if len(recent_races) > 0 and 'prize' in recent_races.columns:
                prize_sum = recent_races['prize'].sum()
                prize_mean = recent_races['prize'].mean()
                
                stats_list.append({
                    'horse_id': horse_id,
                    f'prize_{window}races': prize_sum,
                    f'prize_mean_{window}races': prize_mean
                })
        
        return pd.DataFrame(stats_list)
    
    def _calculate_recent_form(self, horse_results: pd.DataFrame) -> pd.DataFrame:
        """最近の調子を計算"""
        form_list = []
        
        for horse_id in horse_results['horse_id'].unique():
            horse_data = horse_results[horse_results['horse_id'] == horse_id].copy()
            
            if len(horse_data) == 0:
                continue
            
            # 日付でソート
            if 'date' in horse_data.columns:
                horse_data = horse_data.sort_values('date', ascending=False)
            
            # 直近3戦
            recent_3 = horse_data.head(3)
            
            if len(recent_3) > 0 and 'rank' in recent_3.columns:
                recent_form = recent_3['rank'].mean()
                days_since_last = 0  # 最後のレースからの日数（実装時に計算）
                
                form_list.append({
                    'horse_id': horse_id,
                    'recent_form': recent_form,
                    'days_since_last_race': days_since_last
                })
        
        return pd.DataFrame(form_list)
    
    def _add_jockey_trainer_features(self, features: pd.DataFrame, 
                                    race_results: pd.DataFrame) -> pd.DataFrame:
        """騎手・調教師の成績特徴量を追加"""
        features_with_people = features.copy()
        
        # 騎手の成績統計
        if 'jockey_id' in features.columns:
            jockey_stats = self._calculate_people_stats(race_results, 'jockey_id')
            features_with_people = features_with_people.merge(
                jockey_stats, on='jockey_id', how='left'
            )
        
        # 調教師の成績統計
        if 'trainer_id' in features.columns:
            trainer_stats = self._calculate_people_stats(race_results, 'trainer_id')
            features_with_people = features_with_people.merge(
                trainer_stats, on='trainer_id', how='left'
            )
        
        return features_with_people
    
    def _calculate_people_stats(self, race_results: pd.DataFrame, 
                               person_type: str) -> pd.DataFrame:
        """騎手・調教師の統計を計算"""
        stats = race_results.groupby(person_type).agg({
            'rank': ['mean', 'std', 'count'],
            'tansho_odds': 'mean'
        }).round(3)
        
        # 列名を平坦化
        stats.columns = [f'{person_type}_{col[1]}_{col[0]}' if col[1] else f'{person_type}_{col[0]}' 
                        for col in stats.columns]
        
        # 勝率・複勝率を計算
        win_rate = race_results.groupby(person_type)['rank'].apply(lambda x: (x == 1).mean())
        place_rate = race_results.groupby(person_type)['rank'].apply(lambda x: (x <= 3).mean())
        
        stats[f'{person_type}_win_rate'] = win_rate
        stats[f'{person_type}_place_rate'] = place_rate
        
        return stats.reset_index()
    
    def _add_race_condition_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """レース条件特徴量を追加"""
        features_with_conditions = features.copy()
        
        # 距離カテゴリ
        if 'course_len' in features.columns:
            features_with_conditions['distance_category'] = pd.cut(
                features['course_len'], 
                bins=[0, 1200, 1600, 2000, 2400, 5000],
                labels=['短距離', 'マイル', '中距離', '中長距離', '長距離']
            )
        
        # 季節特徴量
        if 'month' in features.columns:
            features_with_conditions['season'] = features['month'].map({
                12: '冬', 1: '冬', 2: '冬',
                3: '春', 4: '春', 5: '春',
                6: '夏', 7: '夏', 8: '夏',
                9: '秋', 10: '秋', 11: '秋'
            })
        
        # 開催場所の特徴量
        if 'place' in features.columns:
            # 関東・関西・地方の分類
            kanto_places = ['東京', '中山', '新潟', '福島']
            kansai_places = ['京都', '阪神', '中京', '小倉']
            
            features_with_conditions['region'] = features['place'].apply(
                lambda x: '関東' if x in kanto_places else '関西' if x in kansai_places else '地方'
            )
        
        return features_with_conditions
    
    def _add_relative_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """相対的特徴量を追加"""
        features_with_relative = features.copy()
        
        # レース内での相対的な位置
        race_group = features_with_relative.groupby('race_id')
        
        # オッズの相対的位置
        if 'tansho_odds' in features.columns:
            features_with_relative['odds_rank'] = race_group['tansho_odds'].rank()
            features_with_relative['odds_percentile'] = race_group['tansho_odds'].rank(pct=True)
        
        # 人気の相対的位置
        if 'popularity' in features.columns:
            features_with_relative['popularity_percentile'] = race_group['popularity'].rank(pct=True)
        
        # 斤量の相対的位置
        if 'impost' in features.columns:
            features_with_relative['impost_diff_from_avg'] = (
                features_with_relative['impost'] - race_group['impost'].transform('mean')
            )
        
        # 馬体重の相対的位置
        if 'weight' in features.columns:
            features_with_relative['weight_percentile'] = race_group['weight'].rank(pct=True)
        
        return features_with_relative
    
    def _encode_categorical_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """カテゴリカル特徴量のエンコーディング"""
        features_encoded = features.copy()
        
        categorical_columns = [
            'jockey_id', 'trainer_id', 'owner_id', 'place', 'race_class',
            'distance_category', 'season', 'region'
        ]
        
        for col in categorical_columns:
            if col in features_encoded.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    features_encoded[f'{col}_encoded'] = self.label_encoders[col].fit_transform(
                        features_encoded[col].astype(str)
                    )
                else:
                    # 既存のエンコーダーを使用
                    try:
                        features_encoded[f'{col}_encoded'] = self.label_encoders[col].transform(
                            features_encoded[col].astype(str)
                        )
                    except ValueError:
                        # 未知のカテゴリがある場合は-1を割り当て
                        features_encoded[f'{col}_encoded'] = -1
        
        return features_encoded
    
    def _handle_missing_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """特徴量の欠損値処理"""
        features_filled = features.copy()
        
        # 数値特徴量の欠損値を0で補完
        numeric_columns = features_filled.select_dtypes(include=[np.number]).columns
        features_filled[numeric_columns] = features_filled[numeric_columns].fillna(0)
        
        # カテゴリカル特徴量の欠損値を'unknown'で補完
        categorical_columns = features_filled.select_dtypes(include=['object']).columns
        features_filled[categorical_columns] = features_filled[categorical_columns].fillna('unknown')
        
        return features_filled
    
    def get_feature_columns(self) -> List[str]:
        """
        機械学習で使用する特徴量列のリストを取得
        
        Returns:
            特徴量列名のリスト
        """
        # 基本特徴量
        feature_columns = [
            'umaban', 'wakuban', 'tansho_odds', 'popularity', 'impost',
            'sex_encoded', 'age', 'weight', 'weight_diff',
            'weather_encoded', 'ground_encoded', 'course_len',
            'year', 'month', 'day_of_week',
            'umaban_normalized', 'wakuban_normalized'
        ]
        
        # 過去成績特徴量
        for window in self.past_race_windows:
            feature_columns.extend([
                f'rank_{window}races', f'rank_std_{window}races',
                f'win_rate_{window}races', f'place_rate_{window}races',
                f'race_count_{window}races', f'prize_{window}races',
                f'prize_mean_{window}races'
            ])
        
        # その他の特徴量
        feature_columns.extend([
            'recent_form', 'days_since_last_race',
            'odds_rank', 'odds_percentile', 'popularity_percentile',
            'impost_diff_from_avg', 'weight_percentile'
        ])
        
        # エンコードされたカテゴリカル特徴量
        encoded_columns = [
            'jockey_id_encoded', 'trainer_id_encoded', 'owner_id_encoded',
            'place_encoded', 'race_class_encoded', 'distance_category_encoded',
            'season_encoded', 'region_encoded'
        ]
        feature_columns.extend(encoded_columns)
        
        return feature_columns

