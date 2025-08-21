"""
データ前処理クラス

収集したレースデータと馬の成績データをクリーニングし、
機械学習に適した形式に変換します。
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import re
import logging

class DataPreprocessor:
    """データ前処理の中核クラス"""
    
    def __init__(self):
        """初期化"""
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # カテゴリカル変数のマッピング
        self.sex_mapping = {'牡': 0, '牝': 1, 'セ': 2}
        self.weather_mapping = {'晴': 0, '曇': 1, '雨': 2, '小雨': 3, '雪': 4}
        self.ground_mapping = {'良': 0, '稍重': 1, '重': 2, '不良': 3}
        self.race_type_mapping = {'芝': 0, 'ダート': 1, '障害': 2}
    
    def preprocess_race_results(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        レース結果データの前処理
        
        Args:
            df: 生のレース結果DataFrame
            
        Returns:
            前処理済みのDataFrame
        """
        self.logger.info("レース結果データの前処理を開始")
        
        df_processed = df.copy()
        
        # 基本的なクリーニング
        df_processed = self._clean_basic_columns(df_processed)
        
        # 数値データの変換
        df_processed = self._convert_numeric_columns(df_processed)
        
        # カテゴリカルデータの変換
        df_processed = self._convert_categorical_columns(df_processed)
        
        # レース条件の解析
        df_processed = self._parse_race_conditions(df_processed)
        
        # 欠損値の処理
        df_processed = self._handle_missing_values(df_processed)
        
        # 異常値の処理
        df_processed = self._handle_outliers(df_processed)
        
        self.logger.info(f"前処理完了: {len(df_processed)}行")
        return df_processed
    
    def _clean_basic_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """基本的な列のクリーニング"""
        df_clean = df.copy()
        
        # 列名の標準化
        column_mapping = {
            '着順': 'rank',
            '枠番': 'wakuban',
            '馬番': 'umaban',
            '馬名': 'horse_name',
            '性齢': 'sex_age',
            '斤量': 'impost',
            '騎手': 'jockey',
            '調教師': 'trainer',
            '人気': 'popularity',
            'オッズ': 'odds',
            '馬体重': 'weight_info',
            'タイム': 'time',
            '着差': 'margin'
        }
        
        for old_name, new_name in column_mapping.items():
            if old_name in df_clean.columns:
                df_clean = df_clean.rename(columns={old_name: new_name})
        
        # 不要な文字の除去
        text_columns = ['horse_name', 'jockey', 'trainer']
        for col in text_columns:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].astype(str).str.strip()
        
        return df_clean
    
    def _convert_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """数値列の変換"""
        df_numeric = df.copy()
        
        # 着順の変換
        if 'rank' in df_numeric.columns:
            df_numeric['rank'] = pd.to_numeric(df_numeric['rank'], errors='coerce')
        
        # 人気の変換
        if 'popularity' in df_numeric.columns:
            df_numeric['popularity'] = pd.to_numeric(df_numeric['popularity'], errors='coerce')
        
        # オッズの変換
        if 'odds' in df_numeric.columns:
            df_numeric['odds'] = pd.to_numeric(df_numeric['odds'], errors='coerce')
        
        # 斤量の変換
        if 'impost' in df_numeric.columns:
            df_numeric['impost'] = pd.to_numeric(df_numeric['impost'], errors='coerce')
        
        # 馬体重の変換
        if 'weight_info' in df_numeric.columns:
            weight_data = self._parse_weight_info(df_numeric['weight_info'])
            df_numeric['weight'] = weight_data['weight']
            df_numeric['weight_diff'] = weight_data['weight_diff']
        
        # タイムの変換
        if 'time' in df_numeric.columns:
            df_numeric['time_seconds'] = self._convert_time_to_seconds(df_numeric['time'])
        
        return df_numeric
    
    def _convert_categorical_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """カテゴリカル列の変換"""
        df_cat = df.copy()
        
        # 性齢の分離
        if 'sex_age' in df_cat.columns:
            sex_age_data = self._parse_sex_age(df_cat['sex_age'])
            df_cat['sex'] = sex_age_data['sex']
            df_cat['age'] = sex_age_data['age']
            df_cat['sex_encoded'] = df_cat['sex'].map(self.sex_mapping)
        
        return df_cat
    
    def _parse_race_conditions(self, df: pd.DataFrame) -> pd.DataFrame:
        """レース条件の解析"""
        df_conditions = df.copy()
        
        if 'race_conditions' in df_conditions.columns:
            conditions_data = df_conditions['race_conditions'].apply(self._extract_race_info)
            
            for key in ['distance', 'surface', 'weather', 'ground_state', 'class']:
                df_conditions[key] = conditions_data.apply(lambda x: x.get(key))
        
        # 天候・馬場状態のエンコーディング
        if 'weather' in df_conditions.columns:
            df_conditions['weather_encoded'] = df_conditions['weather'].map(self.weather_mapping)
        
        if 'ground_state' in df_conditions.columns:
            df_conditions['ground_encoded'] = df_conditions['ground_state'].map(self.ground_mapping)
        
        if 'surface' in df_conditions.columns:
            df_conditions['surface_encoded'] = df_conditions['surface'].map(self.race_type_mapping)
        
        return df_conditions
    
    def _parse_weight_info(self, weight_series: pd.Series) -> Dict[str, pd.Series]:
        """馬体重情報の解析"""
        weight_data = {'weight': [], 'weight_diff': []}
        
        for weight_str in weight_series:
            if pd.isna(weight_str):
                weight_data['weight'].append(np.nan)
                weight_data['weight_diff'].append(np.nan)
                continue
            
            # 馬体重の解析（例: "456(+2)" -> weight=456, weight_diff=2）
            match = re.match(r'(\d+)\(([+-]?\d+)\)', str(weight_str))
            if match:
                weight_data['weight'].append(int(match.group(1)))
                weight_data['weight_diff'].append(int(match.group(2)))
            else:
                # 数値のみの場合
                try:
                    weight_data['weight'].append(int(weight_str))
                    weight_data['weight_diff'].append(0)
                except:
                    weight_data['weight'].append(np.nan)
                    weight_data['weight_diff'].append(np.nan)
        
        return {
            'weight': pd.Series(weight_data['weight']),
            'weight_diff': pd.Series(weight_data['weight_diff'])
        }
    
    def _parse_sex_age(self, sex_age_series: pd.Series) -> Dict[str, pd.Series]:
        """性齢情報の解析"""
        sex_data = []
        age_data = []
        
        for sex_age_str in sex_age_series:
            if pd.isna(sex_age_str):
                sex_data.append(np.nan)
                age_data.append(np.nan)
                continue
            
            # 性齢の解析（例: "牡3" -> sex="牡", age=3）
            match = re.match(r'([牡牝セ])(\d+)', str(sex_age_str))
            if match:
                sex_data.append(match.group(1))
                age_data.append(int(match.group(2)))
            else:
                sex_data.append(np.nan)
                age_data.append(np.nan)
        
        return {
            'sex': pd.Series(sex_data),
            'age': pd.Series(age_data)
        }
    
    def _convert_time_to_seconds(self, time_series: pd.Series) -> pd.Series:
        """タイムを秒に変換"""
        seconds_data = []
        
        for time_str in time_series:
            if pd.isna(time_str):
                seconds_data.append(np.nan)
                continue
            
            # タイムの変換（例: "1:23.4" -> 83.4秒）
            try:
                if ':' in str(time_str):
                    parts = str(time_str).split(':')
                    minutes = int(parts[0])
                    seconds = float(parts[1])
                    total_seconds = minutes * 60 + seconds
                    seconds_data.append(total_seconds)
                else:
                    seconds_data.append(float(time_str))
            except:
                seconds_data.append(np.nan)
        
        return pd.Series(seconds_data)
    
    def _extract_race_info(self, conditions_str: str) -> Dict[str, str]:
        """レース条件文字列から情報を抽出"""
        info = {}
        
        if pd.isna(conditions_str):
            return info
        
        conditions_str = str(conditions_str)
        
        # 距離の抽出
        distance_match = re.search(r'(\d+)m', conditions_str)
        if distance_match:
            info['distance'] = int(distance_match.group(1))
        
        # コースの抽出
        if '芝' in conditions_str:
            info['surface'] = '芝'
        elif 'ダート' in conditions_str or 'ダ' in conditions_str:
            info['surface'] = 'ダート'
        elif '障害' in conditions_str:
            info['surface'] = '障害'
        
        # 天候の抽出
        for weather in ['晴', '曇', '雨', '小雨', '雪']:
            if weather in conditions_str:
                info['weather'] = weather
                break
        
        # 馬場状態の抽出
        for ground in ['良', '稍重', '重', '不良']:
            if ground in conditions_str:
                info['ground_state'] = ground
                break
        
        # クラスの抽出
        if 'G1' in conditions_str:
            info['class'] = 'G1'
        elif 'G2' in conditions_str:
            info['class'] = 'G2'
        elif 'G3' in conditions_str:
            info['class'] = 'G3'
        elif 'L' in conditions_str or 'リステッド' in conditions_str:
            info['class'] = 'L'
        elif 'OP' in conditions_str or 'オープン' in conditions_str:
            info['class'] = 'OP'
        elif '3勝' in conditions_str:
            info['class'] = '3勝'
        elif '2勝' in conditions_str:
            info['class'] = '2勝'
        elif '1勝' in conditions_str:
            info['class'] = '1勝'
        elif '新馬' in conditions_str:
            info['class'] = '新馬'
        elif '未勝利' in conditions_str:
            info['class'] = '未勝利'
        
        return info
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """欠損値の処理"""
        df_filled = df.copy()
        
        # 数値列の欠損値を中央値で補完
        numeric_columns = df_filled.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df_filled[col].isnull().sum() > 0:
                median_value = df_filled[col].median()
                df_filled[col] = df_filled[col].fillna(median_value)
        
        # カテゴリカル列の欠損値を最頻値で補完
        categorical_columns = df_filled.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if df_filled[col].isnull().sum() > 0:
                mode_value = df_filled[col].mode().iloc[0] if len(df_filled[col].mode()) > 0 else 'unknown'
                df_filled[col] = df_filled[col].fillna(mode_value)
        
        return df_filled
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """異常値の処理"""
        df_clean = df.copy()
        
        # 数値列の異常値をIQR法で検出・処理
        numeric_columns = ['odds', 'weight', 'time_seconds']
        
        for col in numeric_columns:
            if col in df_clean.columns:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # 異常値をクリップ
                df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
        
        return df_clean
    
    def create_target_variable(self, df: pd.DataFrame, target_type: str = 'rank') -> pd.DataFrame:
        """
        目的変数の作成
        
        Args:
            df: 前処理済みのDataFrame
            target_type: 目的変数のタイプ ('rank', 'win', 'place')
            
        Returns:
            目的変数が追加されたDataFrame
        """
        df_target = df.copy()
        
        if target_type == 'rank':
            # 着順をそのまま使用
            df_target['target'] = df_target['rank']
        elif target_type == 'win':
            # 1着かどうかの二値分類
            df_target['target'] = (df_target['rank'] == 1).astype(int)
        elif target_type == 'place':
            # 3着以内かどうかの二値分類
            df_target['target'] = (df_target['rank'] <= 3).astype(int)
        
        return df_target

