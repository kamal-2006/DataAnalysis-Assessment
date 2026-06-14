import pandas as pd
import numpy as np
import re
import logging
from typing import Tuple

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def remove_meaningless_feedback(df: pd.DataFrame) -> pd.DataFrame:
    """Removes empty, meaningless, or symbol-only feedback."""
    initial_count = len(df)
    
    # Remove nulls / empty
    df = df.dropna(subset=['feedback_text_clean'])
    df = df[df['feedback_text_clean'].str.strip() != ""]
    
    meaningless_words = {'test', 'testing', 'ok', 'okay', 'meh', 'n/a', 'na', 'null', 'none'}
    
    def is_meaningless(text: str) -> bool:
        if pd.isna(text): 
            return True
        t = text.strip()
        # Exact match noise words
        if t in meaningless_words:
            return True
        # Symbol / punctuation only
        if not re.search(r'[a-z0-9]', t):
            return True
        # < 3 meaningful characters
        meaningful_chars = re.sub(r'[^a-z0-9]', '', t)
        if len(meaningful_chars) < 3:
            return True
        return False
        
    mask = df['feedback_text_clean'].apply(is_meaningless)
    removed_count = mask.sum() + (initial_count - len(df))
    df = df[~mask]
    
    logger.info(f"Removed {removed_count} meaningless/empty rows.")
    return df.copy()

def remove_template_noise(df: pd.DataFrame) -> pd.DataFrame:
    """Removes template noise using Regex on feedback_text_clean."""
    
    # 1. Order / Ticket Noise
    order_pattern = r"(?i)\(?(order\s?#\d+|ticket\s?#\d+|order\sid\s?\d+)\)?"
    
    # 2. Agent Noise
    agent_pattern = r"(?i)(agent\s+\w+\s+(handled\s+this|was\s+assisting|was\s+handling\s+it|handling\s+it)|support\s+agent\s+assigned:\s*\w+)"
    
    # 3. Location Noise
    location_pattern = r"(?i)(-\s*my\s+\w+\s+order\s+in\s+\w+|delivery\s+in\s+\w+\s+issue)"
    
    def clean_noise(text: str) -> str:
        if pd.isna(text): return text
        t = re.sub(order_pattern, '', text)
        t = re.sub(agent_pattern, '', t)
        t = re.sub(location_pattern, '', t)
        # Clean up any leftover multiple spaces due to regex removal
        t = re.sub(r'\s+', ' ', t).strip()
        return t
        
    df['feedback_text_clean'] = df['feedback_text_clean'].apply(clean_noise)
    logger.info("Applied regex pattern removals for template noise (Agent, order suffix, location).")
    return df

def normalize_text(text: str) -> str:
    """Creates fully normalized text for duplicate detection."""
    if pd.isna(text):
        return ""
    # lowercase
    text = text.lower()
    # remove punctuation and special characters (keep only alphanumeric and spaces)
    text = re.sub(r'[^\w\s]', '', text)
    # normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def duplicate_handling(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Handles 3-level duplicate logic and clustering."""
    
    # LEVEL 1: Exact Duplicates (full row identical)
    exact_duplicates = df.duplicated().sum()
    df = df.drop_duplicates()
    logger.info(f"Level 1: Removed {exact_duplicates} exact row duplicates.")
    
    # LEVEL 3: Clustering (Assign Duplicate Group ID)
    # Assign same group ID for identical normalized feedback
    unique_normalized = df[df['normalized_feedback_text'] != '']['normalized_feedback_text'].unique()
    group_map = {text: f"DG{i:03d}" for i, text in enumerate(unique_normalized, 1)}
    
    df['duplicate_group_id'] = df['normalized_feedback_text'].map(group_map)
    # Give isolated None/empty texts their own unique dummy groups or leave them None (but we cleaned empty texts)
    
    duplicate_groups_count = df['duplicate_group_id'].nunique()
    logger.info(f"Level 3: Formed {duplicate_groups_count} duplicate groups.")
    
    # LEVEL 2: Deduplication output
    # Keep earliest timestamp (or lowest id if missing)
    temp_df = df.copy()
    temp_df['sort_time'] = pd.to_datetime(temp_df['timestamp'], errors='coerce').fillna(pd.Timestamp.max)
    temp_df = temp_df.sort_values(['duplicate_group_id', 'sort_time', 'id'])
    
    df_dedup = temp_df.drop_duplicates(subset=['duplicate_group_id'], keep='first').drop(columns=['sort_time'])
    
    removed_in_dedup = len(df) - len(df_dedup)
    logger.info(f"Level 2: Removed {removed_in_dedup} rows for deduplicated reporting dataset.")
    
    return df, df_dedup

def main():
    logger.info("Starting Step 3: Feedback Cleaning and Duplicate Trap Handling")
    
    # Use standard loading (assuming step 2 columns standardized)
    # Either using step2_standardized_data.csv OR customer_feedback_raw.csv where we quickly standardize columns
    
    input_file = 'step2_standardized_data.csv'
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        df = pd.read_csv('customer_feedback_raw.csv')
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        df.columns = ['id', 'timestamp', 'source', 'rating', 'feedback_text']
        
    original_row_count = len(df)
    
    # 3.1 Create backup
    df['feedback_text_original'] = df['feedback_text']
    
    # 3.2 Basic text cleaning
    # Lowercase, space strip, replace multi-spaces/newlines
    df['feedback_text_clean'] = df['feedback_text'].astype(str).str.lower()
    df['feedback_text_clean'] = df['feedback_text_clean'].replace('nan', '')
    df['feedback_text_clean'] = df['feedback_text_clean'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())
    
    # 3.3 Meaningless
    df = remove_meaningless_feedback(df)
    
    # 3.4 Template noise
    df = remove_template_noise(df)
    
    # 3.5 Normalize for dup detection
    df['normalized_feedback_text'] = df['feedback_text_clean'].apply(normalize_text)
    
    # Re-apply meaningless filter just in case stripping noise left strings empty
    df = df[df['normalized_feedback_text'] != ""]
    
    # 3.6 / 3.7 Deduplication Strategy
    df_cleaned, df_dedup = duplicate_handling(df)
    
    # Save output
    df_cleaned.to_csv('customer_feedback_cleaned.csv', index=False)
    df_dedup.to_csv('customer_feedback_deduplicated.csv', index=False)
    
    logger.info(f"Pipeline complete. Original rows: {original_row_count} -> Final cleaned rows: {len(df_cleaned)}")
    logger.info("Saved customer_feedback_cleaned.csv and customer_feedback_deduplicated.csv.")

if __name__ == "__main__":
    main()
