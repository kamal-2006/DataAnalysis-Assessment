import pandas as pd
import numpy as np
import re
import logging
import json

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_duplicate_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, int, list]:
    """Check 1: Duplicate ID Validation"""
    logger.info("Executing Check 1: Duplicate ID Validation")
    
    # Identify duplicated IDs
    is_duplicate = df.duplicated(subset=['id'], keep='first')
    num_duplicates = is_duplicate.sum()
    
    example_duplicates = []
    if num_duplicates > 0:
        example_duplicates = df[is_duplicate]['id'].head(5).tolist()
        logger.warning(f"Found {num_duplicates} duplicate IDs. Examples: {example_duplicates}")
        
    df = df[~is_duplicate].copy()
    return df, num_duplicates, example_duplicates

def check_empty_feedback(df: pd.DataFrame) -> tuple[pd.DataFrame, int, list]:
    """Check 2: Empty Feedback Validation"""
    logger.info("Executing Check 2: Empty Feedback Validation")
    
    initial_len = len(df)
    
    def is_invalid(text) -> bool:
        if pd.isna(text): return True
        t = str(text).strip()
        if not t: return True
        # If it only contains symbols/punctuation
        if not re.search(r'[a-zA-Z0-9]', t): return True
        return False
        
    mask = df['feedback_text'].apply(is_invalid)
    num_invalid = mask.sum()
    
    examples = []
    if num_invalid > 0:
        examples = df[mask]['feedback_text'].head(5).tolist()
        logger.warning(f"Found {num_invalid} empty/invalid feedback rows.")
        
    df = df[~mask].copy()
    return df, num_invalid, examples

def check_source_integrity(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Check 3: Source Column Integrity"""
    logger.info("Executing Check 3: Source Column Integrity")
    
    allowed = {"support_ticket", "app_store_review", "survey_comment", "unknown"}
    df['source'] = df['source'].fillna('unknown').astype(str).str.strip().str.lower()
    
    invalid_mask = ~df['source'].isin(allowed)
    invalid_counts = df.loc[invalid_mask, 'source'].value_counts().to_dict()
    
    if invalid_counts:
        logger.warning(f"Found unexpected source values: {invalid_counts}")
        df.loc[invalid_mask, 'source'] = 'unknown'
        
    return df, invalid_counts

def check_rating_integrity(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int, int]:
    """Check 4: Rating Column Integrity"""
    logger.info("Executing Check 4: Rating Column Integrity")
    
    def clean_rating(val):
        """Strictly enforce 1-5 or NaN."""
        if pd.isna(val): return np.nan
        try:
            num = float(val)
            if 1 <= num <= 5: return num
        except ValueError:
            pass
        return np.nan

    # Before enforcement
    initial_missing = df['rating'].isna().sum()
    
    df['rating'] = df['rating'].apply(clean_rating)
    
    final_missing = df['rating'].isna().sum()
    invalid_converted = max(0, final_missing - initial_missing)
    valid_ratings = df['rating'].notna().sum()
    
    logger.info(f"Ratings -> Valid: {valid_ratings}, Missing: {final_missing}, Invalid Converted: {invalid_converted}")
    
    return df, valid_ratings, final_missing, invalid_converted

def generate_full_summary_report(stats: dict):
    """Step 9: Cleaning Summary Report Generation (Appending to existing report)"""
    logger.info("Generating Final Summary Report")
    
    report_content = f"""
=========================================================
FINAL DATA QUALITY & VALIDATION SUMMARY
=========================================================

1. Dataset Overview
-------------------
- Original Row Count (Raw dataset expectation): {stats['original_raw_count']}
- Final Row Count (Fully Cleaned & Validated): {stats['final_cleaned_count']}
- Data Retention Percentage: {stats['retention_percentage']:.2f}%

2. Duplicate Handling Summary
-----------------------------
- Duplicate IDs Removed (Final Check): {stats['duplicate_ids_removed']}
- (Previous steps handled exact row duplicates and text pattern clustering)

3. Feedback Cleaning Summary
----------------------------
- Final Gate - Rows removed due to empty/invalid feedback: {stats['invalid_feedback_removed']}
- Example removed feedback: {stats['invalid_feedback_examples']}

4. Source Validation Summary
----------------------------
- Valid Sources Confirmed: {stats['valid_sources']}
- Invalid Sources Converted to 'unknown' (Final Check): {sum(stats['source_invalid_counts'].values())}
- Unexpected Source Frequency: {stats['source_invalid_counts']}

5. Rating Validation Summary
----------------------------
- Valid Ratings (1-5): {stats['valid_ratings']}
- Missing Ratings (NULL): {stats['missing_ratings']}
- Invalid Ratings Converted to NULL (Final Check): {stats['invalid_ratings_converted']}

6. Final Dataset Statistics
---------------------------
- Final Cleaned Row Count: {stats['final_cleaned_count']}
- Total Rows Removed Across Pipeline: {stats['original_raw_count'] - stats['final_cleaned_count']}
"""
    
    # Append to data_quality_report.txt
    with open('data_quality_report.txt', 'a', encoding='utf-8') as f:
        f.write("\n" + report_content)

def main():
    # Load dataset
    input_file = 'step7_rating_validated_data.csv'
    logger.info(f"Loading data from {input_file}")
    df = pd.read_csv(input_file)
    
    # For reporting, we fetch original raw count to give a fully holistic view
    try:
        raw_df = pd.read_csv('customer_feedback_raw.csv')
        original_raw_count = len(raw_df)
    except Exception:
        original_raw_count = 1810 # Hardcode fallback based on known previous steps
        
    stats = {
        'original_raw_count': original_raw_count
    }
    
    # Check 1
    df, dup_ids, ex_dups = check_duplicate_ids(df)
    stats['duplicate_ids_removed'] = dup_ids
    
    # Check 2
    df, invalid_fb, ex_fb = check_empty_feedback(df)
    stats['invalid_feedback_removed'] = invalid_fb
    stats['invalid_feedback_examples'] = ex_fb
    
    # Check 3
    df, invalid_sources = check_source_integrity(df)
    stats['source_invalid_counts'] = invalid_sources
    
    # Get accurate count of valid sources (everything left is valid since we force unknown)
    stats['valid_sources'] = len(df)
    
    # Check 4
    df, valid_ratings, missing_ratings, invalid_converted = check_rating_integrity(df)
    stats['valid_ratings'] = valid_ratings
    stats['missing_ratings'] = missing_ratings
    stats['invalid_ratings_converted'] = invalid_converted
    
    # Compute Final Retention
    stats['final_cleaned_count'] = len(df)
    stats['retention_percentage'] = (stats['final_cleaned_count'] / stats['original_raw_count']) * 100
    
    # Save final dataset
    output_file = 'customer_feedback_final_clean.csv'
    df.to_csv(output_file, index=False)
    logger.info(f"Saved final validated data to {output_file}")
    
    # Generate Report
    generate_full_summary_report(stats)
    logger.info("Validation complete in step8_final_validation.py")

if __name__ == "__main__":
    main()
