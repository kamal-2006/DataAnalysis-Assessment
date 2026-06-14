import pandas as pd
import numpy as np
import re
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def normalize_text(text):
    """
    Normalizes text for duplicate detection:
    - lowercase
    - strip punctuation
    - remove extra spaces
    """
    if pd.isna(text):
        return ""
    # Lowercase
    t = str(text).lower()
    # Remove punctuation
    t = re.sub(r'[^\w\s]', '', t)
    # Remove extra spaces
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def main():
    logger.info("Starting Step 4: Duplicate Detection")
    
    # Load dataset from Step 2
    input_file = 'step2_standardized_data.csv'
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        df = pd.read_csv('customer_feedback_raw.csv')
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
        df.columns = ['id', 'timestamp', 'source', 'rating', 'feedback_text']

    initial_count = len(df)
    logger.info(f"Initial record count: {initial_count}")

    # LEVEL 1: Exact Row Duplicates
    exact_dups_mask = df.duplicated(keep='first')
    exact_dup_count = exact_dups_mask.sum()
    df = df[~exact_dups_mask]
    logger.info(f"Removed exact row duplicates: {exact_dup_count}")

    # Create normalized text field for LEVEL 2 & 3
    df['normalized_feedback_text'] = df['feedback_text'].apply(normalize_text)

    # Sort data to ensure we keep the earliest valid record when dropping duplicates
    # Missing timestamps will be sent to the end
    df['temp_sort_date'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.sort_values(by=['temp_sort_date', 'id'], na_position='last')

    # LEVEL 2 & 3: Remove duplicate normalized feedback messages (Near Duplicate Detection)
    # We ignore empty strings if any exist to avoid collapsing all empty feedbacks into one, 
    # but based on rules, we apply exact duplication logic on the normalized field.
    near_dups_mask = df.duplicated(subset=['normalized_feedback_text'], keep='first')
    near_dup_count = near_dups_mask.sum()
    df = df[~near_dups_mask]
    
    logger.info(f"Removed normalized/near duplicate records: {near_dup_count}")

    # Cleanup temp columns
    df = df.drop(columns=['temp_sort_date'])
    
    final_count = len(df)
    logger.info(f"Final deduplicated record count: {final_count}")
    logger.info(f"Total duplicates removed: {initial_count - final_count}")

    # Save final output
    output_file = 'step4_deduplicated_data.csv'
    df.to_csv(output_file, index=False)
    logger.info(f"Saved deduplicated data to {output_file}")

if __name__ == "__main__":
    main()
