"""
データフェッチャー

スクレイパーを使用してデータを効率的に収集し、保存するクラス
"""

import os
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pickle
import logging
from tqdm import tqdm

from .scraper import NetkeibaScraper

class DataFetcher:
    """データ収集と保存を管理するクラス"""
    
    def __init__(self, data_dir: str = "data/raw", scraper: Optional[NetkeibaScraper] = None):
        """
        初期化
        
        Args:
            data_dir: データ保存ディレクトリ
            scraper: NetkeibaScraperインスタンス
        """
        self.data_dir = data_dir
        self.scraper = scraper or NetkeibaScraper()
        
        # ディレクトリ作成
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(f"{data_dir}/race_results", exist_ok=True)
        os.makedirs(f"{data_dir}/horse_results", exist_ok=True)
        os.makedirs(f"{data_dir}/odds", exist_ok=True)
        
        # ログ設定
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def fetch_year_data(self, year: int, save_interval: int = 100) -> Dict[str, int]:
        """
        指定年の全データを取得
        
        Args:
            year: 対象年
            save_interval: 保存間隔（レース数）
            
        Returns:
            収集統計の辞書
        """
        self.logger.info(f"{year}年のデータ収集を開始")
        
        stats = {
            'kaisai_dates': 0,
            'race_ids': 0,
            'race_results': 0,
            'horse_results': 0,
            'odds': 0
        }
        
        # 開催日一覧を取得
        kaisai_dates = self.scraper.scrape_kaisai_dates(year)
        stats['kaisai_dates'] = len(kaisai_dates)
        
        # 開催日ごとにデータを収集
        all_race_results = []
        all_horse_results = []
        processed_horses = set()
        
        for date in tqdm(kaisai_dates, desc="開催日処理"):
            # レースID一覧を取得
            race_ids = self.scraper.scrape_race_ids(date)
            stats['race_ids'] += len(race_ids)
            
            for race_id in race_ids:
                # レース結果を取得
                race_result = self.scraper.scrape_race_results(race_id)
                if race_result is not None:
                    all_race_results.append(race_result)
                    stats['race_results'] += 1
                    
                    # 馬の過去成績を取得
                    if '馬番' in race_result.columns:
                        for _, row in race_result.iterrows():
                            horse_id = self._extract_horse_id(row)
                            if horse_id and horse_id not in processed_horses:
                                horse_result = self.scraper.scrape_horse_results(horse_id)
                                if horse_result is not None:
                                    all_horse_results.append(horse_result)
                                    stats['horse_results'] += 1
                                processed_horses.add(horse_id)
                    
                    # オッズ情報を取得
                    odds_data = self.scraper.scrape_odds(race_id)
                    if odds_data:
                        self._save_odds_data(race_id, odds_data)
                        stats['odds'] += 1
                
                # 定期保存
                if len(all_race_results) % save_interval == 0:
                    self._save_intermediate_data(all_race_results, all_horse_results, year)
        
        # 最終保存
        self._save_final_data(all_race_results, all_horse_results, year)
        
        self.logger.info(f"{year}年のデータ収集完了: {stats}")
        return stats
    
    def fetch_recent_data(self, days: int = 7) -> Dict[str, int]:
        """
        最近のデータを取得
        
        Args:
            days: 過去何日分のデータを取得するか
            
        Returns:
            収集統計の辞書
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        self.logger.info(f"最近{days}日分のデータを収集")
        
        stats = {'race_results': 0, 'odds': 0}
        
        current_date = start_date
        while current_date <= end_date:
            date_str = current_date.strftime('%Y-%m-%d')
            race_ids = self.scraper.scrape_race_ids(date_str)
            
            for race_id in race_ids:
                # レース結果を取得
                race_result = self.scraper.scrape_race_results(race_id)
                if race_result is not None:
                    self._save_race_result(race_id, race_result)
                    stats['race_results'] += 1
                
                # オッズ情報を取得
                odds_data = self.scraper.scrape_odds(race_id)
                if odds_data:
                    self._save_odds_data(race_id, odds_data)
                    stats['odds'] += 1
            
            current_date += timedelta(days=1)
        
        return stats
    
    def _extract_horse_id(self, row: pd.Series) -> Optional[str]:
        """
        レース結果から馬IDを抽出
        
        Args:
            row: レース結果の行
            
        Returns:
            馬ID
        """
        # 実際の実装では、HTMLから馬IDを抽出する必要があります
        # ここではサンプル実装
        if '馬名' in row:
            # 馬名から馬IDを推定（実際にはHTMLのリンクから取得）
            horse_name = str(row['馬名'])
            # 簡易的な馬ID生成（実際の実装では適切に抽出）
            return f"horse_{hash(horse_name) % 1000000:06d}"
        return None
    
    def _save_race_result(self, race_id: str, race_result: pd.DataFrame):
        """レース結果を保存"""
        filepath = f"{self.data_dir}/race_results/{race_id}.csv"
        race_result.to_csv(filepath, index=False, encoding='utf-8')
    
    def _save_odds_data(self, race_id: str, odds_data: Dict[str, pd.DataFrame]):
        """オッズデータを保存"""
        filepath = f"{self.data_dir}/odds/{race_id}.pkl"
        with open(filepath, 'wb') as f:
            pickle.dump(odds_data, f)
    
    def _save_intermediate_data(self, race_results: List[pd.DataFrame], 
                              horse_results: List[pd.DataFrame], year: int):
        """中間データを保存"""
        if race_results:
            combined_race = pd.concat(race_results, ignore_index=True)
            filepath = f"{self.data_dir}/race_results_{year}_temp.csv"
            combined_race.to_csv(filepath, index=False, encoding='utf-8')
        
        if horse_results:
            combined_horse = pd.concat(horse_results, ignore_index=True)
            filepath = f"{self.data_dir}/horse_results_{year}_temp.csv"
            combined_horse.to_csv(filepath, index=False, encoding='utf-8')
    
    def _save_final_data(self, race_results: List[pd.DataFrame], 
                        horse_results: List[pd.DataFrame], year: int):
        """最終データを保存"""
        if race_results:
            combined_race = pd.concat(race_results, ignore_index=True)
            filepath = f"{self.data_dir}/race_results_{year}.csv"
            combined_race.to_csv(filepath, index=False, encoding='utf-8')
            self.logger.info(f"レース結果保存: {filepath}")
        
        if horse_results:
            combined_horse = pd.concat(horse_results, ignore_index=True)
            filepath = f"{self.data_dir}/horse_results_{year}.csv"
            combined_horse.to_csv(filepath, index=False, encoding='utf-8')
            self.logger.info(f"馬成績保存: {filepath}")
    
    def load_race_results(self, year: int) -> Optional[pd.DataFrame]:
        """
        保存されたレース結果を読み込み
        
        Args:
            year: 対象年
            
        Returns:
            レース結果のDataFrame
        """
        filepath = f"{self.data_dir}/race_results_{year}.csv"
        if os.path.exists(filepath):
            return pd.read_csv(filepath, encoding='utf-8')
        return None
    
    def load_horse_results(self, year: int) -> Optional[pd.DataFrame]:
        """
        保存された馬成績を読み込み
        
        Args:
            year: 対象年
            
        Returns:
            馬成績のDataFrame
        """
        filepath = f"{self.data_dir}/horse_results_{year}.csv"
        if os.path.exists(filepath):
            return pd.read_csv(filepath, encoding='utf-8')
        return None
    
    def get_available_years(self) -> List[int]:
        """
        利用可能な年のリストを取得
        
        Returns:
            年のリスト
        """
        years = []
        for filename in os.listdir(self.data_dir):
            if filename.startswith('race_results_') and filename.endswith('.csv'):
                try:
                    year = int(filename.split('_')[2].split('.')[0])
                    years.append(year)
                except (IndexError, ValueError):
                    continue
        return sorted(years)
    
    def cleanup(self):
        """リソースのクリーンアップ"""
        if self.scraper:
            self.scraper.close_driver()

