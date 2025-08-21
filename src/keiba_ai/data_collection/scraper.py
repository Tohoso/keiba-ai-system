"""
netkeiba.comスクレイパー

レース情報、馬の成績、オッズ情報などを収集するクラス
"""

import time
import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import logging

class NetkeibaScraper:
    """netkeiba.comからデータを収集するスクレイパー"""
    
    def __init__(self, headless: bool = True, wait_time: float = 1.0):
        """
        初期化
        
        Args:
            headless: ヘッドレスモードで実行するか
            wait_time: リクエスト間の待機時間（秒）
        """
        self.headless = headless
        self.wait_time = wait_time
        self.driver = None
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        # ログ設定
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def _setup_driver(self):
        """Seleniumドライバーのセットアップ"""
        if self.driver is None:
            chrome_options = Options()
            if self.headless:
                chrome_options.add_argument('--headless')
            chrome_options.add_argument('--no-sandbox')
            chrome_options.add_argument('--disable-dev-shm-usage')
            chrome_options.add_argument('--disable-gpu')
            
            service = Service(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=chrome_options)
    
    def close_driver(self):
        """ドライバーを閉じる"""
        if self.driver:
            self.driver.quit()
            self.driver = None
    
    def scrape_kaisai_dates(self, year: int) -> List[str]:
        """
        指定年の開催日一覧を取得
        
        Args:
            year: 対象年
            
        Returns:
            開催日のリスト（YYYY-MM-DD形式）
        """
        self.logger.info(f"開催日一覧を取得中: {year}年")
        
        kaisai_dates = []
        
        for month in range(1, 13):
            url = f"https://db.netkeiba.com/race/list/{year}{month:02d}/"
            
            try:
                response = self.session.get(url)
                response.raise_for_status()
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # 開催日のリンクを取得
                date_links = soup.find_all('a', href=lambda x: x and '/race/list/' in x)
                
                for link in date_links:
                    href = link.get('href')
                    if href and len(href.split('/')[-2]) == 8:  # YYYYMMDD形式
                        date_str = href.split('/')[-2]
                        formatted_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
                        if formatted_date not in kaisai_dates:
                            kaisai_dates.append(formatted_date)
                
                time.sleep(self.wait_time)
                
            except Exception as e:
                self.logger.error(f"開催日取得エラー ({year}/{month:02d}): {e}")
        
        kaisai_dates.sort()
        self.logger.info(f"取得完了: {len(kaisai_dates)}日分")
        return kaisai_dates
    
    def scrape_race_ids(self, date: str) -> List[str]:
        """
        指定日のレースID一覧を取得
        
        Args:
            date: 対象日（YYYY-MM-DD形式）
            
        Returns:
            レースIDのリスト
        """
        date_str = date.replace('-', '')
        url = f"https://db.netkeiba.com/race/list/{date_str}/"
        
        race_ids = []
        
        try:
            response = self.session.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # レースIDのリンクを取得
            race_links = soup.find_all('a', href=lambda x: x and '/race/' in x and len(x.split('/')[-2]) == 12)
            
            for link in race_links:
                href = link.get('href')
                if href:
                    race_id = href.split('/')[-2]
                    if race_id not in race_ids:
                        race_ids.append(race_id)
            
            time.sleep(self.wait_time)
            
        except Exception as e:
            self.logger.error(f"レースID取得エラー ({date}): {e}")
        
        return race_ids
    
    def scrape_race_results(self, race_id: str) -> Optional[pd.DataFrame]:
        """
        レース結果を取得
        
        Args:
            race_id: レースID
            
        Returns:
            レース結果のDataFrame
        """
        url = f"https://db.netkeiba.com/race/{race_id}/"
        
        try:
            response = self.session.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # レース結果テーブルを取得
            result_table = soup.find('table', class_='race_table_01')
            if not result_table:
                return None
            
            # テーブルをDataFrameに変換
            df = pd.read_html(str(result_table))[0]
            
            # レース情報を追加
            race_info = self._extract_race_info(soup)
            for key, value in race_info.items():
                df[key] = value
            
            df['race_id'] = race_id
            
            time.sleep(self.wait_time)
            return df
            
        except Exception as e:
            self.logger.error(f"レース結果取得エラー ({race_id}): {e}")
            return None
    
    def scrape_horse_results(self, horse_id: str) -> Optional[pd.DataFrame]:
        """
        馬の過去成績を取得
        
        Args:
            horse_id: 馬ID
            
        Returns:
            馬の過去成績のDataFrame
        """
        url = f"https://db.netkeiba.com/horse/{horse_id}/"
        
        try:
            response = self.session.get(url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # 成績テーブルを取得
            result_table = soup.find('table', class_='db_h_race_results')
            if not result_table:
                return None
            
            # テーブルをDataFrameに変換
            df = pd.read_html(str(result_table))[0]
            df['horse_id'] = horse_id
            
            time.sleep(self.wait_time)
            return df
            
        except Exception as e:
            self.logger.error(f"馬成績取得エラー ({horse_id}): {e}")
            return None
    
    def _extract_race_info(self, soup: BeautifulSoup) -> Dict[str, str]:
        """
        レース情報を抽出
        
        Args:
            soup: BeautifulSoupオブジェクト
            
        Returns:
            レース情報の辞書
        """
        race_info = {}
        
        try:
            # レース名
            race_title = soup.find('h1')
            if race_title:
                race_info['race_name'] = race_title.get_text(strip=True)
            
            # レース条件
            race_data = soup.find('div', class_='race_data')
            if race_data:
                race_info['race_conditions'] = race_data.get_text(strip=True)
            
            # 開催場所
            race_place = soup.find('p', class_='race_place')
            if race_place:
                race_info['place'] = race_place.get_text(strip=True)
                
        except Exception as e:
            self.logger.error(f"レース情報抽出エラー: {e}")
        
        return race_info
    
    def scrape_odds(self, race_id: str) -> Optional[Dict[str, pd.DataFrame]]:
        """
        オッズ情報を取得
        
        Args:
            race_id: レースID
            
        Returns:
            オッズ情報の辞書（単勝、複勝、馬連など）
        """
        odds_data = {}
        
        # 単勝・複勝オッズ
        tansho_url = f"https://db.netkeiba.com/race/{race_id}/odds/"
        
        try:
            response = self.session.get(tansho_url)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # 単勝オッズテーブル
            tansho_table = soup.find('table', class_='odds_table')
            if tansho_table:
                odds_data['tansho'] = pd.read_html(str(tansho_table))[0]
            
            time.sleep(self.wait_time)
            
        except Exception as e:
            self.logger.error(f"オッズ取得エラー ({race_id}): {e}")
        
        return odds_data if odds_data else None

