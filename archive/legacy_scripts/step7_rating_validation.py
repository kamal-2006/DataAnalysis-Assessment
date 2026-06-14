
import pandas as pd
import numpy as np
import re
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def extract_rating(val) -> float:
    """
    Extracts a numeric rating between 1 and 5.
    Handles text variations like '5 stars', '4/5', '3 '.
    Returns np.nan for invalid or missing values.
    """
    if pd.isna(val):
        return np.nan
    
    val_str = str(val).strip().lower()
    
    # If the string is completely empty, it's missing
    if not val_str or val_str in ['nan', 'none', 'null']:
        return np.nan
        
    # Extract the first valid floating point or integer number
    match = re.search(r'(\d+(\.\d+)?)', val_str)
    if match:
        num = float(match.group(1))
        # Ensure it falls strictly between 1 and 5
        if 1 <= num <= 5:
            # We assume a valid rating, returning as float
            # e.g., 4.0 or 5.0
            return num
            
    # If no valid number between 1 and 5 found, return NaN (invalid converted to Null)
    return np.nan

def validate_and_standardize_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans and standardizes the 'rating' column."""
    logger.info("Starting Step 7: Rating Validation and Standardization")
    
    initial_count = len(df)
    
    # Backup original rating
    df['rating_original'] = df['rating']
    
    # Track originally missing ratings (using pandas natively handling NaN/None and treating string 'nan' appropriately)
    # Be careful not to misclassify the text "nan" if it sneaks in.
    is_missing_initially = df['rating'].isna() | df['rating'].astype(str).str.strip().str.lower().isin(['nan', 'none', 'null', ''])
    missing_initial_count = is_missing_initially.sum()
    
    # Apply standardizer
    df['rating'] = df['rating'].apply(extract_rating)
    
    # Determine stats
    valid_count = df['rating'].notna().sum()
    missing_after_count = df['rating'].isna().sum()
    
    # Invalid ratings that were converted to NULL:
    # They were NOT missing initially, but ARE missing after cleaning
    invalid_converted_count = missing_after_count - missing_initial_count
    
    # Fallback to zero if logic gives negatives due to anomalies
    invalid_converted_count = max(0, invalid_converted_count)

    # Logging
    logger.info(f"Total Rows: {initial_count}")
    logger.info(f"Originally Missing Ratings: {missing_initial_count}")
    logger.info(f"Valid Ratings Produced (1-5): {valid_count}")
    logger.info(f"Invalid Ratings converted to NULL: {invalid_converted_count}")
    
    # Append to data_quality_report.txt
    with open('data_quality_report.txt', 'a', encoding='utf-8') as f:
        f.write("\n=========================================================\n")
        f.write("STEP 7: RATING VALIDATION REPORT\n")
        f.write("=========================================================\n")
        f.write(f"Total Rows Processed: {initial_count}\n")
        f.write(f"Originally Missing: {missing_initial_count}\n")
        f.write(f"Valid Clean Ratings (1-5): {valid_count}\n")
        f.write(f"Invalid Values converted to NULL: {invalid_converted_count}\n")
        
    return df

def main():
    # Load dataset
    input_file = 'step6_source_validated_data.csv'
    logger.info(f"Loading data from {input_file}")
    
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        # Fallback to previous step
        df = pd.read_csv('step5_timestamp_standardized_data.csv')
        
    df = validate_and_standardize_ratings(df)
    
    # Save final output
    output_file = 'step7_rating_validated_data.csv'
    df.to_csv(output_file, index=False)
    logger.info(f"Saved rating validated data to {output_file}")

if __name__ == "__main__":
    main()
