import pandas as pd
import numpy as np
import logging
import re
from pathlib import Path
from typing import Tuple, Dict, Any

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV safely, handle encoding, log dataset size."""
    logger.info(f"Loading data from {filepath}...")
    try:
        df = pd.read_csv(filepath, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='latin1')
    
    logger.info(f"Loaded dataset with {len(df)} rows and {len(df.columns)} columns.")
    return df

def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and apply trimming."""
    logger.info("Standardizing columns...")
    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    # Ensure mandatory columns exist
    expected_cols = ['id', 'timestamp', 'source', 'rating', 'feedback_text']
    for col in expected_cols:
        if col not in df.columns:
            logger.warning(f"Missing expected column: {col}")
    return df

def clean_feedback_text(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """Remove meaningless text, emojis, punctuation, template artifacts."""
    logger.info("Cleaning feedback text...")
    initial_len = len(df)
    
    # Fill NAs to empty strings for text processing
    df['feedback_text'] = df['feedback_text'].fillna('')
    
    meaningless_words = {'test', 'testing', 'na', 'n/a', 'null', 'none', 'meh', 'ok', 'okay'}
    
    def apply_clean(text: str) -> str:
        t = str(text)
        # Remove template noise artifacts
        t = re.sub(r"(?i)\(?(order\s?#\d+|ticket\s?#\d+|order\sid\s?\d+)\)?", '', t)
        t = re.sub(r"(?i)(agent\s+\w+\s+(handled\s+this|was\s+assisting|was\s+handling\s+it|handling\s+it)|support\s+agent\s+assigned:\s*\w+)", '', t)
        t = re.sub(r"(?i)(-\s*my\s+\w+\s+order\s+in\s+\w+|delivery\s+in\s+\w+\s+issue)", '', t)
        t = re.sub(r'\s+', ' ', t).strip()
        return t

    df['feedback_text'] = df['feedback_text'].apply(apply_clean)
    
    def is_invalid(text: str) -> bool:
        t = text.lower().strip()
        if not t: return True
        if t in meaningless_words: return True
        if not re.search(r'[a-z0-9]', t): return True
        meaningful_chars = re.sub(r'[^a-z0-9]', '', t)
        if len(meaningful_chars) < 3: return True
        return False
        
    mask = df['feedback_text'].apply(is_invalid)
    invalid_removed = mask.sum()
    df = df[~mask].copy()
    
    # We remove invalid feedback because data that carries no sentiment 
    # or meaning only pollutes downstream AI models and reporting metrics.
    empty_removed = initial_len - len(df)
    logger.info(f"Removed {empty_removed} rows due to empty/meaningless feedback.")
    return df, empty_removed, invalid_removed

def normalize_text_for_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Create normalized text for precise deduplication."""
    logger.info("Normalizing text for duplicates...")
    
    def normalize(text: str) -> str:
        t = str(text).lower()
        t = re.sub(r'[^\w\s]', '', t)
        t = re.sub(r'\s+', ' ', t).strip()
        return t
        
    df['normalized_feedback'] = df['feedback_text'].apply(normalize)
    return df

def remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove exact and normalized text duplicates, keeping first occurrence."""
    logger.info("Removing duplicates...")
    initial_len = len(df)
    
    # Engineering Note: We remove duplicates based on normalized text to prevent 
    # category inflation and skewed analytics. Heavy templated duplicates 
    # artificially bloat certain sentiment clusters.
    
    # Sort to Ensure deterministic dropping (e.g. keeping oldest timestamp if parsed)
    # Using a quick parse just for sorting stability
    df['temp_sort'] = pd.to_datetime(df['timestamp'], errors='coerce').fillna(pd.Timestamp.max)
    df = df.sort_values(['normalized_feedback', 'temp_sort', 'id'])
    
    # Deduplicate
    df = df.drop_duplicates(subset=['normalized_feedback'], keep='first')
    df = df.drop(columns=['temp_sort'])
    
    duplicates_removed = initial_len - len(df)
    logger.info(f"Removed {duplicates_removed} duplicate row(s).")
    return df, duplicates_removed

def clean_timestamp(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Convert valid timestamps to YYYY-MM-DD HH:MM:SS, set invalid to NaT/None."""
    logger.info("Cleaning timestamps...")
    
    # Engineering Note: We do NOT impute invalid timestamps. Trend analysis 
    # relies on factual temporal data; guessing timestamps introduces fatal flaws.
    missing_initial = df['timestamp'].isna().sum() | df['timestamp'].astype(str).str.strip().eq('').sum()
    
    df['timestamp'] = df['timestamp'].replace(['', 'null', 'nan', 'unknown', 'None'], np.nan)
    
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
    invalid_or_missing_after = df['timestamp'].isna().sum()
    invalid_failed_parse = max(0, invalid_or_missing_after - missing_initial)
    
    # Format safely for CSV output (preserving nulls without 'NaT' text)
    df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
    
    return df, invalid_failed_parse

def validate_source(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Ensure source contains strictly permitted values or 'unknown'."""
    logger.info("Validating source column...")
    allowed = {"support_ticket", "app_store_review", "survey_comment"}
    
    df['source'] = df['source'].astype(str).str.strip().str.lower()
    invalid_mask = ~df['source'].isin(allowed)
    invalid_count = invalid_mask.sum()
    
    # Convert garbage/invalid to unknown
    df.loc[invalid_mask, 'source'] = 'unknown'
    return df, invalid_count

def validate_rating(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, int]:
    """Extract numeric 1-5 ratings natively, failing anomalous values to NULL."""
    logger.info("Validating ratings...")
    
    def extract_num(val):
        if pd.isna(val): return np.nan
        val_str = str(val).strip().lower()
        if not val_str or val_str in ['nan', 'none', 'null']: return np.nan
        
        match = re.search(r'(\d+(\.\d+)?)', val_str)
        if match:
            num = float(match.group(1))
            if 1 <= num <= 5: return num
        return np.nan

    initial_missing = df['rating'].isna().sum() | df['rating'].astype(str).str.strip().str.lower().eq('nan').sum()
    
    df['rating'] = df['rating'].apply(extract_num)
    
    final_missing = df['rating'].isna().sum()
    invalid_converted = max(0, final_missing - initial_missing)
    valid_ratings = df['rating'].notna().sum()
    
    # Engineering Note: Invalid ratings are set to NULL rather than 
    # having their row dropped because the feedback text itself still 
    # holds immense value for AI topic extraction.
    return df, valid_ratings, invalid_converted

def generate_report(stats: Dict[str, Any], filepath: str):
    """Write data quality report including cleaning statistics."""
    logger.info("Generating report...")
    report = f"""=========================================================
DATA QUALITY SUMMARY REPORT
=========================================================
1. Dataset Overview
- Original row count: {stats['original_rows']}
- Final row count: {stats['final_rows']}

2. Duplicate Handling Summary
- Exact/Normalized duplicate rows removed: {stats['duplicates_removed']}

3. Feedback Cleaning Summary
- Rows removed due to empty/meaningless/noise: {stats['meaningless_removed']}

4. Source Validation Summary
- Invalid sources converted to 'unknown': {stats['invalid_sources']}

5. Rating Validation Summary
- Valid ratings (1-5): {stats['valid_ratings']}
- Invalid ratings converted to NULL: {stats['invalid_ratings']}

6. Final Dataset Statistics
- Final cleaned row count: {stats['final_rows']}
- Total rows removed during cleaning: {stats['original_rows'] - stats['final_rows']}
- Data retention percentage: {(stats['final_rows'] / stats['original_rows']) * 100:.2f}%
=========================================================
"""
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(report)
    logger.info(f"Report saved to {filepath}")

def export_final_data(df: pd.DataFrame, filepath: str):
    """Export STRICTLY the required columns, stripping all helper fields."""
    logger.info("Exporting final clean data...")
    cols_to_keep = ['id', 'timestamp', 'source', 'rating', 'feedback_text']
    
    df_final = df[cols_to_keep].copy()
    
    # Sorting by ID for final consistency
    df_final = df_final.sort_values('id')
    df_final.to_csv(filepath, index=False)
    logger.info(f"Data saved to {filepath}")

def main():
    stats = {}
    input_file = "customer_feedback_raw.csv"
    output_file = "customer_feedback_cleaned.csv"
    report_file = "data_quality_report.txt"
    
    # 1. Load data
    df = load_data(input_file)
    stats['original_rows'] = len(df)
    
    # 2. Standardize columns
    df = standardize_columns(df)
    
    # 3. Clean feedback text
    df, empty_rm, invalid_rm = clean_feedback_text(df)
    stats['meaningless_removed'] = empty_rm
    
    # 4. Normalize text
    df = normalize_text_for_duplicates(df)
    
    # 5. Remove duplicates
    df, dups_rm = remove_duplicates(df)
    stats['duplicates_removed'] = dups_rm
    
    # 6. Clean timestamp
    df, ts_failed = clean_timestamp(df)
    
    # 7. Validate source
    df, src_invalid = validate_source(df)
    stats['invalid_sources'] = src_invalid
    
    # 8. Validate rating
    df, valid_rating_count, invalid_rating_count = validate_rating(df)
    stats['valid_ratings'] = valid_rating_count
    stats['invalid_ratings'] = invalid_rating_count
    
    # Gather Final stats
    stats['final_rows'] = len(df)
    stats['total_removed'] = stats['original_rows'] - stats['final_rows']
    
    # 9. Generate report
    generate_report(stats, report_file)
    
    # 10. Export final data
    export_final_data(df, output_file)
    
    # FINAL CONSOLE OUTPUT
    print("")
    print(f"Original Rows: {stats['original_rows']}")
    print(f"Rows Removed: {stats['total_removed']}")
    print(f"Final Rows: {stats['final_rows']}")
    print(f"Output Saved: {output_file}")
    print(f"Report Saved: {report_file}")

if __name__ == "__main__":
    main()
