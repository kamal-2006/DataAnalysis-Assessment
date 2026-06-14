import pandas as pd
import numpy as np
import re
import logging
from typing import Tuple

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_date_ambiguity(ts: str) -> bool:
    """
    Checks if a timestamp string is inherently ambiguous 
    (e.g., MM/DD/YYYY vs DD/MM/YYYY where both values are <= 12).
    """
    if pd.isna(ts):
        return False
    ts_str = str(ts).strip()
    
    # Check for slash formatted dates like 03/08/2024 or 08/03/2024
    if re.search(r'\d{1,2}/\d{1,2}/\d{2,4}', ts_str):
        # Extract the date part assuming it might have a time attached
        date_part = ts_str.split(' ')[0]
        parts = date_part.split('/')
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            # If both first and second parts are <= 12, it's ambiguous
            if int(parts[0]) <= 12 and int(parts[1]) <= 12 and int(parts[0]) != int(parts[1]):
                return True
    
    # Check for dash formatted dates like 03-08-2024
    if re.search(r'\d{1,2}-\d{1,2}-\d{2,4}', ts_str):
        date_part = ts_str.split(' ')[0]
        parts = date_part.split('-')
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            if int(parts[0]) <= 12 and int(parts[1]) <= 12 and int(parts[0]) != int(parts[1]):
                return True
                
    return False

def standardize_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes the timestamp column to YYYY-MM-DD HH:MM:SS format."""
    logger.info("Starting Step 5: Timestamp Cleaning and Standardization")
    
    initial_count = len(df)
    
    # Ensure missing inputs are handled properly before parsing
    df['timestamp'] = df['timestamp'].replace(['', 'unknown', 'nan', 'None'], np.nan)
    missing_initial = df['timestamp'].isna().sum()
    
    # STEP 5.5 - Flag Ambiguous Dates
    df['date_ambiguity_flag'] = df['timestamp'].apply(check_date_ambiguity)
    ambiguous_count = df['date_ambiguity_flag'].sum()
    
    # STEP 5.1 & 5.2 - Parse Dates
    # Note: We suppress the dayfirst warning because we are explicitly capturing 
    # the ambiguity in our flag. Pandas will make a default assumption.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        df['parsed_temp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    
    # Any timestamp that failed to parse completely will become NaT
    missing_after_parse = df['parsed_temp'].isna().sum()
    invalid_count = missing_after_parse - missing_initial
    
    # STEP 5.3 - Standardized Column YYYY-MM-DD HH:MM:SS
    # Convert valid parsed timestamps to string format, keeping NaT
    df['timestamp_standardized'] = df['parsed_temp'].dt.strftime('%Y-%m-%d %H:%M:%S')
    
    # Replace the string 'NaT' representation back to true pandas NaT
    df['timestamp_standardized'] = df['timestamp_standardized'].replace('NaT', np.nan)
    
    valid_count = df['timestamp_standardized'].notna().sum()
    
    # Cleanup temp column
    df = df.drop(columns=['parsed_temp'])
    
    # STEP 5.6 - Logging
    logger.info(f"Total timestamps processed: {initial_count}")
    logger.info(f"Valid standardized timestamps: {valid_count}")
    logger.info(f"Invalid timestamps (could not parse): {invalid_count}")
    logger.info(f"Missing timestamps (originally blank): {missing_initial}")
    logger.info(f"Ambiguous timestamps flagged: {ambiguous_count}")
    
    # Append to data_quality_report.txt
    with open('data_quality_report.txt', 'a') as f:
        f.write("\n=========================================================\n")
        f.write("STEP 5: TIMESTAMP STANDARDIZATION REPORT\n")
        f.write("=========================================================\n")
        f.write(f"Total Processed: {initial_count}\n")
        f.write(f"Valid Standardized: {valid_count}\n")
        f.write(f"Invalid Failed Parsing: {invalid_count}\n")
        f.write(f"Missing Initially: {missing_initial}\n")
        f.write(f"Ambiguous Flagged: {ambiguous_count}\n")
        
    return df

def main():
    # Use the output from Step 4
    input_file = 'step4_deduplicated_data.csv'
    logger.info(f"Loading data from {input_file}")
    
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        # Fallback to step 2 if 4 doesn't exist to ensure standalone execution works
        df = pd.read_csv('step2_standardized_data.csv')
        
    df = standardize_timestamps(df)
    
    output_file = 'step5_timestamp_standardized_data.csv'
    df.to_csv(output_file, index=False)
    logger.info(f"Saved timestamp standardized data to {output_file}")

if __name__ == "__main__":
    main()
