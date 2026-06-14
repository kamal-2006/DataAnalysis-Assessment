import pandas as pd
import numpy as np
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def validate_and_standardize_sources(df: pd.DataFrame) -> pd.DataFrame:
    """Validates and standardizes the 'source' column according to rules."""
    logger.info("Starting Step 6: Source Validation and Standardization")
    
    initial_count = len(df)
    
    # 1. Backup original source
    df['source_original'] = df['source']
    
    # 2. Normalize
    # Handle NaNs first to avoid converting true NaNs to the string 'nan'
    df['source'] = df['source'].fillna('')
    
    # Lowercase, strip leading/trailing whitespace
    df['source'] = df['source'].astype(str).str.lower().str.strip()
    
    # Remove hidden spaces/tabs by collapsing internal whitespaces to a single space,
    # though valid ones have underscores. If they have spaces, they will just become "unknown".
    df['source'] = df['source'].replace(to_replace=r'\s+', value=' ', regex=True)
    
    # 3. Allowed values
    allowed_sources = {
        "support_ticket",
        "app_store_review",
        "survey_comment"
    }
    
    # 4. Handle Invalid and Unexpected values
    is_valid = df['source'].isin(allowed_sources)
    
    # Store unexpected values for reporting
    df_unexpected = df[~is_valid].copy()
    
    # Map empty/whitespace strings to a clear generic token for reporting before summarizing
    df_unexpected['source_report'] = df_unexpected['source_original'].fillna('NULL')
    df_unexpected.loc[df_unexpected['source_report'].astype(str).str.strip() == '', 'source_report'] = 'EMPTY_STRING'
    
    unexpected_counts = df_unexpected['source_report'].value_counts().to_dict()
    total_unknown = len(df_unexpected)
    valid_count = initial_count - total_unknown
    
    # Convert invalid/unrecognized values to "unknown"
    df.loc[~is_valid, 'source'] = 'unknown'
    
    # 5. Logging
    logger.info(f"Total rows processed: {initial_count}")
    logger.info(f"Count of valid sources: {valid_count}")
    logger.info(f"Count of unknown sources: {total_unknown}")
    
    if total_unknown > 0:
        logger.info(f"Unexpected values frequencies: {unexpected_counts}")
        
    # Append to data_quality_report.txt
    with open('data_quality_report.txt', 'a', encoding='utf-8') as f:
        f.write("\n=========================================================\n")
        f.write("STEP 6: SOURCE VALIDATION REPORT\n")
        f.write("=========================================================\n")
        f.write(f"Total Processed: {initial_count}\n")
        f.write(f"Valid Sources: {valid_count}\n")
        f.write(f"Unknown Sources: {total_unknown}\n")
        if total_unknown > 0:
            f.write("Unexpected Values Found:\n")
            for val, count in unexpected_counts.items():
                f.write(f"  - '{val}': {count}\n")
        else:
            f.write("No unexpected values found.\n")
            
    return df

def main():
    # Load dataset
    input_file = 'step5_timestamp_standardized_data.csv'
    logger.info(f"Loading data from {input_file}")
    
    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        # Fallback to previous step if 5 doesn't exist
        logger.warning(f"File {input_file} not found. Searching for previous step output.")
        df = pd.read_csv('step4_deduplicated_data.csv')
        
    df = validate_and_standardize_sources(df)
    
    # Save final output
    output_file = 'step6_source_validated_data.csv'
    df.to_csv(output_file, index=False)
    logger.info(f"Saved source validated data to {output_file}")

if __name__ == "__main__":
    main()
